"""
Valutazione del rilevatore sui file di test, con scelta di test e metodo.

Test:
  1  phy_att_1, con label_1.csv riferite al tank 1
  3  phy_att_3, con l'elenco degli attacchi all'impianto (project.pdf)
  4  phy_att_4, con l'elenco degli attacchi all'impianto (project.pdf)
Metodo:
  classico  orizzonte 10 s, soglia al 99.5 percentile, persistenza 6
  avanzato  orizzonte 5 s e doppia soglia (rete e soglie di sensibilita.py)
  ensemble  avanzato + LSTM su T5 + regola sulla pompa 6 (ablation.py); solo test 3
  nominale  avanzato, ma l'allarme vale solo se anche la variazione del livello e'
            fuori dai limiti osservati nei dati nominali; solo test 4
  ablation_rete  confronto tra le varianti della rete avanzata, addestrate prima con
            ablation_rete.py; solo test 3 e 4

Qui non si addestra e non si tara nulla: reti e soglie sono gia' fissate.

Metriche (dal PDF del corso, "Performance evaluation"):
  per campione: matrice di confusione, precision, recall, FPR, F1, accuracy
                (solo test 1: gli altri non hanno etichette per il tank 1)
  per evento:   event recall, ritardo, event precision, falsi allarmi al giorno

Uso (serve TensorFlow):
  python valutazione.py                               chiede test e metodo
  python valutazione.py --test 3 --metodo avanzato    senza domande
  python valutazione.py --output CARTELLA             usa un'altra cartella
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import CARTELLA, OUTPUT, carica, dividi, normalizza
from rilevatore import calcola_allarme, calcola_errori
from scelta_finestra import ATTUATORI, LIVELLO

# Un valore anomalo resta in memoria per finestra + orizzonte = 30 + 10 secondi.
# Un allarme entro questo tempo dalla fine dell'evento e' attribuito all'evento;
# allarmi piu' vicini di cosi' formano un solo episodio.
TOLLERANZA = 40

# Metodo nominale: i limiti si ricavano dagli istanti nominali con gli stessi comandi
# e un livello di partenza simile, poi si allargano. Con MARGINE = 1 si aggiunge per
# lato una volta l'ampiezza dell'intervallo nominale, come in regola_p6.py.
RAGGIO = 75             # differenza massima di livello, in unita' del sensore
MARGINE = 1.0
MIN_ESEMPI = 3          # con meno esempi nominali l'allarme non viene annullato

# Durata tipica di un ciclo del tank 1, in secondi: l'effetto di un attacco puo'
# comparire solo quando il ciclo arriva alla fase che usa il componente colpito.
CICLO = 290

# Elenchi di project.pdf: inizio, fine, attacco, coinvolge_T1, visibile_T1
#   coinvolge_T1  il bersaglio e' la pompa 2, la pompa 4 o il PLC1
#   visibile_T1   durante l'attacco il valore registrato di T1 e' anomalo: resta
#                 bloccato, o cambia a una velocita' incoerente con pompe e valvole
# Le due cose non coincidono: il flood contro l'HMI (test 3, attacco 2) non colpisce
# il tank 1, ma blocca la registrazione di tutti i serbatoi. visibile_T1 e' un
# giudizio sui dati grezzi, non sugli allarmi: non esistono etichette ufficiali.
ATTACCHI = {
    3: ("2021-04-09", [
        ("19:43:17", "19:44:08", "guasto pompa 4", True, True),
        ("19:45:52", "19:46:21", "ICMP flood HMI", False, True),
        ("19:49:54", "19:50:48", "guasto valvola 20", False, False),
        ("19:54:00", "19:54:45", "guasto pompa 2", True, True),
        ("19:55:29", "19:56:15", "ICMP flood PLC1", True, True),
        ("19:58:02", "19:59:09", "MITM PLC3 e PLC4", False, False),
        ("20:01:18", "20:02:03", "MITM PLC3 e PLC4", False, False),
    ]),
    4: ("2022-02-21", [
        ("14:47:34", "14:47:34", "SYN scan PLC1", True, False),
        ("14:48:17", "14:48:17", "FIN scan PLC2", False, False),
        ("14:48:45", "14:48:45", "XMAS scan PLC4", False, False),
        ("14:49:26", "14:49:26", "Null scan PLC3", False, False),
        ("14:51:34", "14:51:34", "SYN scan PLC2", False, False),
        ("14:52:18", "14:52:59", "ICMP flood PLC1 (IP di PLC4)", True, True),
        ("14:55:46", "14:56:23", "guasto pompa 2", True, True),
        ("14:57:26", "14:57:46", "ICMP flood PLC1 (IP di PLC1)", True, True),
        ("14:58:24", "14:59:19", "perdita tank 4", False, False),
        ("15:01:56", "15:02:34", "guasto pompa 4", True, True),
        ("15:04:11", "15:07:31", "MITM PLC3 e PLC4", False, False),
        ("15:09:07", "15:09:07", "SYN scan PLC4", False, False),
        ("15:09:26", "15:09:26", "FIN scan PLC2", False, False),
        ("15:12:25", "15:13:55", "TCP flood PLC1 (IP di HMI)", True, False),
    ]),
}

SCURO, ARANCIO, ROSSO = "#243447", "#D96528", "#d62728"


def carica_etichette(percorso):
    """Label_1 per istante. Nel file l'ora e' scritta con i punti."""
    df = pd.read_csv(percorso)
    df.index = pd.to_datetime(df["Time"], format="%d/%m/%Y %H.%M.%S")
    return df["Label_1"].astype(int)


def episodi(attivo, distanza=1):
    """Tratti (inizio, fine) in cui la serie e' vera, uniti se piu' vicini di distanza."""
    tratti = []
    for t in attivo.index[attivo.to_numpy(bool)]:
        if tratti and (t - tratti[-1][1]).total_seconds() <= distanza:
            tratti[-1][1] = t
        else:
            tratti.append([t, t])
    return [tuple(t) for t in tratti]


def rapporto(a, b):
    return a / b if b else float("nan")


def metriche_campione(vero, allarme):
    vero, allarme = np.asarray(vero, bool), np.asarray(allarme, bool)
    TP, FP = int((allarme & vero).sum()), int((allarme & ~vero).sum())
    FN, TN = int((~allarme & vero).sum()), int((~allarme & ~vero).sum())
    return {"TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "precision": rapporto(TP, TP + FP), "recall": rapporto(TP, TP + FN),
            "fpr": rapporto(FP, FP + TN), "f1": rapporto(2 * TP, 2 * TP + FP + FN),
            "accuracy": rapporto(TP + TN, len(vero)),
            "accuracy_senza_allarmi": rapporto(FP + TN, len(vero))}


def metriche_evento(vero, allarme, tolleranza=TOLLERANZA):
    """Rilevamento e ritardo di ogni evento; episodi di allarme corretti e falsi."""
    margine = pd.Timedelta(seconds=tolleranza)
    eventi = episodi(vero)
    dettagli = []
    for inizio, fine in eventi:
        dentro = allarme.loc[inizio:fine + margine]
        primo = dentro.idxmax() if dentro.any() else None
        dettagli.append({
            "inizio": inizio, "fine": fine, "primo_allarme": primo,
            "ritardo_s": (primo - inizio).total_seconds() if dentro.any() else np.nan,
            "copertura": float(allarme.loc[inizio:fine].mean())})
    allarmi = []
    for a, b in episodi(allarme, tolleranza):
        corretto = any(a <= fine + margine and b >= inizio for inizio, fine in eventi)
        allarmi.append({"inizio": a, "fine": b,
                        "durata_s": int((b - a).total_seconds()) + 1,
                        "corretto": corretto})
    return (pd.DataFrame(dettagli),
            pd.DataFrame(allarmi, columns=["inizio", "fine", "durata_s", "corretto"]))


def stampa_risultati(m, eventi, allarmi, secondi):
    print("                    allarme    nessun allarme")
    print(f"anomalia reale     {m['TP']:>8} {m['FN']:>17}")
    print(f"normale            {m['FP']:>8} {m['TN']:>17}")

    print("\nPer campione (ogni secondo)")
    print(f"  Precision  {m['precision']:.3f}   allarmi corretti / allarmi totali")
    print(f"  Recall     {m['recall']:.3f}   secondi anomali segnalati (TPR)")
    print(f"  FPR        {m['fpr']:.3f}   secondi normali con allarme")
    print(f"  F1         {m['f1']:.3f}")
    print(f"  Accuracy   {m['accuracy']:.3f}   poco utile: senza mai dare allarmi "
          f"sarebbe {m['accuracy_senza_allarmi']:.3f}")

    rilevati = eventi["primo_allarme"].notna()
    falsi = int((~allarmi["corretto"].astype(bool)).sum())
    print(f"\nPer evento (tolleranza {TOLLERANZA} s)")
    print(f"  Event recall     {rilevati.sum()}/{len(eventi)}")
    print(f"  Event precision  {len(allarmi) - falsi}/{len(allarmi)}")
    if rilevati.any():
        print(f"  Ritardo          mediano {eventi['ritardo_s'].median():.0f} s, "
              f"massimo {eventi['ritardo_s'].max():.0f} s")
    print(f"  Falsi allarmi    {falsi} episodi in {secondi / 60:.0f} minuti "
          f"(proiezione: {falsi * 86400 / secondi:.0f} al giorno)")

    ora = "%H:%M:%S"
    print("\nEventi reali")
    for e in eventi.itertuples():
        esito = (f"rilevato dopo {e.ritardo_s:.0f} s, copertura {e.copertura:.0%}"
                 if pd.notna(e.ritardo_s) else "NON RILEVATO")
        print(f"  {e.inizio:{ora}} - {e.fine:{ora}}  {esito}")
    print("Episodi di allarme")
    for a in allarmi.itertuples():
        print(f"  {a.inizio:{ora}} - {a.fine:{ora}}  {a.durata_s:>4} s  "
              f"{'corretto' if a.corretto else 'FALSO ALLARME'}")


def grafico_test(r, soglia, eventi, titolo, percorso, soglia_alta=None,
                 nome_banda="anomalia vera", numeri=False):
    """Livello, residuo con soglia e allarmi; bande rosse = anomalie o attacchi."""
    minuti = (r.index - r.index[0]).total_seconds() / 60
    fig, assi = plt.subplots(3, 1, figsize=(13, 8.5), sharex=True,
                             height_ratios=[3, 2.5, 1])
    livello, residuo, allarmi = assi
    livello.plot(minuti, r["reale"], lw=1.6, color=SCURO, label="misurato")
    livello.plot(minuti, r["previsto"], lw=1, color=ARANCIO,
                 label="previsto dalla rete")
    livello.set_ylabel("livello di T1")
    livello.set_title(titolo, loc="left")
    residuo.plot(minuti, r["residuo"], lw=0.9, color=SCURO)
    residuo.axhline(soglia, color=ARANCIO, ls="--", label=f"soglia = {soglia:.1f}")
    if soglia_alta is not None:
        residuo.axhline(soglia_alta, color=ROSSO, ls=":",
                        label=f"soglia alta = {soglia_alta:.1f}")
    residuo.set_ylabel("residuo")
    allarmi.fill_between(minuti, 0, r["allarme"].astype(int), step="mid",
                         color=ARANCIO, alpha=0.8)
    allarmi.set_yticks([0, 1], ["quiete", "ALLARME"])
    allarmi.set_xlabel(f"minuti dalle {r.index[0]:%H:%M:%S}")
    for ax in assi:
        for i, e in enumerate(eventi.itertuples()):
            a, b = ((t - r.index[0]).total_seconds() / 60 for t in (e.inizio, e.fine))
            ax.axvspan(a, b, color=ROSSO, alpha=0.18, lw=0,
                       label=nome_banda if i == 0 and ax is livello else None)
            if numeri:       # la linea rende visibili gli attacchi di 1 secondo
                ax.axvline(a, color=ROSSO, lw=0.8, alpha=0.6)
                if ax is residuo:
                    ax.text(a, 0.97, f" {i + 1}", color=ROSSO, fontsize=9, va="top",
                            transform=ax.get_xaxis_transform())
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.margins(x=0)
    livello.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    residuo.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    fig.align_ylabels()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def calcola_risultati(modello, scaler, p, nome_file):
    """Livello reale e previsto, residuo e allarme per ogni secondo del file."""
    X = carica(CARTELLA / nome_file)
    # Normalizzazione con media e std del training
    errori = calcola_errori(modello, normalizza(X, scaler["media"], scaler["std"]),
                            scaler.loc[LIVELLO, "std"], p["orizzonte"])
    alta = p.get("soglia_alta")
    r = pd.DataFrame({"reale": X[LIVELLO].loc[errori.index], "errore": errori})
    r["previsto"] = r["reale"] - r["errore"]
    r["residuo"] = errori.abs()
    r["allarme"] = calcola_allarme(r["residuo"], p["soglia"], p["persistenza"], alta)
    print(f"{len(X)} secondi nel file, soglia {p['soglia']:.2f}, "
          f"persistenza {p['persistenza']}"
          + (f", soglia alta {alta:.2f}" if alta is not None else ""))
    return r


def variazioni(X, h):
    """Per ogni istante: livello h secondi prima, variazione e comandi prima e dopo."""
    stato = X[ATTUATORI].astype(int).astype(str).agg("".join, axis=1)
    prima = X[LIVELLO].shift(h)
    return pd.DataFrame({"livello": prima, "variazione": X[LIVELLO] - prima,
                         "comandi": stato.shift(h) + ">" + stato}).dropna()


def variazione_nominale(X, h):
    """
    Vero dove il livello, negli ultimi h secondi, e' cambiato come nei dati nominali.
    I limiti vengono solo da training e validation di phy_norm.
    """
    parti = dividi(carica(CARTELLA / "phy_norm.csv"))
    nominali = pd.concat([variazioni(parti[n], h) for n in ("train", "valid")])
    gruppi = dict(list(nominali.groupby("comandi")))
    v = variazioni(X, h)
    esito = []
    for livello, variazione, comandi in zip(v["livello"], v["variazione"], v["comandi"]):
        g = gruppi.get(comandi)
        simili = (g.loc[(g["livello"] - livello).abs() <= RAGGIO, "variazione"]
                  if g is not None else [])
        if len(simili) < MIN_ESEMPI:
            esito.append(False)
            continue
        basso, alto = simili.min(), simili.max()
        margine = MARGINE * (alto - basso)
        esito.append(basso - margine <= variazione <= alto + margine)
    return pd.Series(esito, index=v.index)


def valuta(modello, scaler, p, cartella, titolo="Test 1"):
    """
    Test 1: confronta gli allarmi con le etichette del tank 1, stampa le metriche
    e salva grafici e tabelle in cartella. Restituisce risultati e metriche.
    """
    r = calcola_risultati(modello, scaler, p, "phy_att_1.csv")
    # Unione per orario: i due file non hanno le stesse righe
    r = r.join(carica_etichette(CARTELLA / "label_1.csv").rename("vero"), how="inner")
    print(f"{len(r)} secondi valutati (con residuo ed etichetta)\n")

    m = metriche_campione(r["vero"], r["allarme"])
    eventi, allarmi = metriche_evento(r["vero"] == 1, r["allarme"])
    stampa_risultati(m, eventi, allarmi, len(r))

    alta = p.get("soglia_alta")
    r.to_csv(cartella / "test1_risultati.csv")
    pd.Series(m, name="valore").to_csv(cartella / "test1_metriche.csv")
    grafico_test(r, p["soglia"], eventi, titolo, cartella / "test1.png", alta)
    # Ingrandimento: dal minuto prima del primo evento a 3 minuti dopo l'ultimo
    zoom = r.loc[eventi["inizio"].min() - pd.Timedelta(minutes=1):
                 eventi["fine"].max() + pd.Timedelta(minutes=3)]
    grafico_test(zoom, p["soglia"], eventi, f"{titolo}, intorno all'anomalia",
                 cartella / "test1_zoom.png", alta)
    print(f"\nSalvati in {cartella}: test1.png, test1_zoom.png, "
          "test1_risultati.csv, test1_metriche.csv")
    return r, m, eventi, allarmi


def elenco_attacchi(test):
    giorno, righe = ATTACCHI[test]
    df = pd.DataFrame(righe, columns=["inizio", "fine", "attacco", "coinvolge_T1",
                                      "visibile_T1"])
    for c in ("inizio", "fine"):
        df[c] = pd.to_datetime(giorno + " " + df[c])
    df.index = pd.RangeIndex(1, len(df) + 1, name="n")
    return df


def associa(attacchi, allarme):
    """
    Collega gli allarmi agli attacchi, con regole fissate prima del test:
      durante         allarme tra l'inizio e la fine + TOLLERANZA di un attacco
                      visibile su T1
      coincidenza     come sopra, ma nessuno degli attacchi e' visibile su T1:
                      l'allarme ha un'altra causa (es. fine svuotamento)
      dopo            allarme iniziato piu' tardi, entro un ciclo dalla fine e prima
                      dell'attacco seguente: forse un effetto tardivo, da verificare
      falso allarme   tutto il resto
    """
    margine = pd.Timedelta(seconds=TOLLERANZA)
    secondo = pd.Timedelta(seconds=1)
    seguente = attacchi["inizio"].shift(-1).fillna(allarme.index[-1] + secondo)
    limite = np.minimum(seguente, attacchi["fine"] + pd.Timedelta(seconds=CICLO))

    tratti = []
    for a, b in episodi(allarme, TOLLERANZA):
        durante = [n for n, t in attacchi.iterrows()
                   if a <= t["fine"] + margine and b >= t["inizio"]]
        dopo = [n for n, t in attacchi.iterrows() if t["fine"] < a < limite[n]]
        visibile = attacchi.loc[durante, "visibile_T1"].any()
        esito, n = (("durante" if visibile else "coincidenza", durante) if durante else
                    ("dopo", dopo) if dopo else ("falso allarme", []))
        tratti.append({"inizio": a, "fine": b, "esito": esito,
                       "attacchi": ", ".join(map(str, n)),
                       "durata_s": int((b - a).total_seconds()) + 1})
    tratti = pd.DataFrame(tratti, columns=["inizio", "fine", "esito", "attacchi",
                                           "durata_s"])

    attacchi = attacchi.copy()
    attacchi["esito"], attacchi["ritardo_s"] = "nessun allarme", np.nan
    for n, t in attacchi.iterrows():
        dentro = allarme.loc[t["inizio"]:t["fine"] + margine]
        tardivi = tratti[(tratti["esito"] == "dopo")
                         & (tratti["attacchi"] == str(n))]
        if dentro.any():
            # se l'allarme era gia' acceso non e' merito di questo attacco
            gia = bool(allarme.get(t["inizio"] - secondo, False))
            attacchi.loc[n, "esito"] = ("gia' acceso" if gia else "allarme"
                                        if t["visibile_T1"] else "coincidenza")
            if not gia:
                attacchi.loc[n, "ritardo_s"] = (dentro.idxmax()
                                                - t["inizio"]).total_seconds()
        elif len(tardivi):
            attacchi.loc[n, "esito"] = "allarme tardivo"
            attacchi.loc[n, "ritardo_s"] = (tardivi["inizio"].iloc[0]
                                            - t["inizio"]).total_seconds()
    return attacchi, tratti


def valuta_elenco(modello, scaler, p, cartella, test, titolo, nominale=False):
    """
    Test 3 e 4: confronta gli allarmi con l'elenco degli attacchi all'impianto.
    Con nominale=True annulla gli allarmi in cui il livello cambia in modo nominale.
    """
    r = calcola_risultati(modello, scaler, p, f"phy_att_{test}.csv")
    if nominale:
        prima = int(r["allarme"].sum())
        X = carica(CARTELLA / f"phy_att_{test}.csv")
        r["allarme"] &= ~variazione_nominale(X, p["orizzonte"]).loc[r.index]
        print(f"Controllo nominale: annullati {prima - int(r['allarme'].sum())} secondi "
              f"di allarme su {prima}")
    attacchi, tratti = associa(elenco_attacchi(test), r["allarme"])

    print("\nAttacchi (* = coinvolge pompa 2, pompa 4 o PLC1; v = visibile su T1)")
    for n, a in attacchi.iterrows():
        ritardo = f" dopo {a['ritardo_s']:.0f} s" if pd.notna(a["ritardo_s"]) else ""
        print(f"  {n:>2}{'*' if a['coinvolge_T1'] else ' '}"
              f"{'v' if a['visibile_T1'] else ' '} {a['inizio']:%H:%M:%S} - "
              f"{a['fine']:%H:%M:%S}  {a['attacco']:<30} {a['esito']}{ritardo}")
    print("Episodi di allarme")
    for t in tratti.itertuples():
        print(f"  {t.inizio:%H:%M:%S} - {t.fine:%H:%M:%S}  {t.durata_s:>4} s  {t.esito}"
              + (f" (attacco {t.attacchi})" if t.attacchi else ""))

    rilevati = attacchi["esito"] == "allarme"
    su_t1, visibili = attacchi["coinvolge_T1"], attacchi["visibile_T1"]
    conta = tratti["esito"].value_counts()
    falsi = int(conta.get("falso allarme", 0))
    print(f"\nPer evento (tolleranza {TOLLERANZA} s)")
    print(f"  Event recall     {(rilevati & visibili).sum()}/{visibili.sum()} sugli "
          f"attacchi visibili su T1 ({(rilevati & su_t1).sum()}/{su_t1.sum()} su quelli "
          f"che coinvolgono T1, {rilevati.sum()}/{len(attacchi)} su tutti)")
    print(f"  Event precision  {conta.get('durante', 0)}/{len(tratti)} episodi durante "
          "un attacco visibile su T1")
    if rilevati.any():
        ritardi = attacchi.loc[rilevati, "ritardo_s"]
        print(f"  Ritardo          mediano {ritardi.median():.0f} s, "
              f"massimo {ritardi.max():.0f} s")
    print(f"  Coincidenze      {conta.get('coincidenza', 0)} episodi durante attacchi "
          "non visibili su T1")
    print(f"  Da verificare    {conta.get('dopo', 0)} episodi dopo un attacco: effetto "
          "tardivo o falso allarme")
    print(f"  Falsi allarmi    {falsi} episodi in {len(r) / 60:.0f} minuti "
          f"(proiezione: {falsi * 86400 / len(r):.0f} al giorno)")
    coincidenze = tratti[tratti["esito"] == "coincidenza"]
    if len(coincidenze):
        print("Attenzione: questi allarmi cadono durante un attacco, ma T1 non ne mostra "
              "gli effetti.\nNon contano come rilevamenti; vanno verificati sul grafico: "
              + ", ".join(f"{t:%H:%M:%S}" for t in coincidenze["inizio"]))

    base = f"test{test}"
    r.to_csv(cartella / f"{base}_risultati.csv")
    attacchi.to_csv(cartella / f"{base}_attacchi.csv")
    tratti.to_csv(cartella / f"{base}_allarmi.csv", index=False)
    grafico_test(r, p["soglia"], attacchi, titolo, cartella / f"{base}.png",
                 p.get("soglia_alta"), "attacco all'impianto", numeri=True)
    print(f"\nSalvati in {cartella}: {base}.png, {base}_risultati.csv, "
          f"{base}_attacchi.csv, {base}_allarmi.csv")
    return r, attacchi, tratti


def valuta_ensemble(output, cartella, test, titolo):
    """Test 3 con l'ensemble: allarme quando scatta almeno un componente."""
    from ablation import disegna, prepara      # qui: ablation importa questo modulo

    d = prepara(output, test)
    per_comp = pd.DataFrame(d["allarmi"]).fillna(False).astype(bool)
    allarme = per_comp.any(axis=1)
    # Allarmi che un componente da' durante un attacco di cui vede l'effetto
    validi = (per_comp & ~pd.DataFrame(d["estranei"]).astype(bool)).any(axis=1)
    ritardi = pd.DataFrame(d["ritardi"]).reindex(d["attacchi"].index)
    attacchi = d["attacchi"][["inizio", "fine", "attacco"]].copy()
    attacchi["ritardo_s"] = ritardi.min(axis=1)
    attacchi["rilevato_da"] = [" + ".join(riga.dropna().index)
                               for _, riga in ritardi.iterrows()]
    tratti = pd.DataFrame([
        {"inizio": a, "fine": b, "durata_s": int((b - a).total_seconds()) + 1,
         "componenti": " + ".join(per_comp.columns[per_comp.loc[a:b].any()]),
         "corretto": bool(validi.loc[a:b].any())}
        for a, b in episodi(allarme, TOLLERANZA)],
        columns=["inizio", "fine", "durata_s", "componenti", "corretto"])

    print("\nAttacchi")
    for n, a in attacchi.iterrows():
        esito = (f"allarme dopo {a['ritardo_s']:.0f} s ({a['rilevato_da']})"
                 if a["rilevato_da"] else "non rilevato")
        print(f"  {n:>2} {a['inizio']:%H:%M:%S} - {a['fine']:%H:%M:%S}  "
              f"{a['attacco']:<30} {esito}")
    print("Episodi di allarme")
    for t in tratti.itertuples():
        print(f"  {t.inizio:%H:%M:%S} - {t.fine:%H:%M:%S}  {t.durata_s:>4} s  "
              f"{'corretto' if t.corretto else 'estraneo agli attacchi'} "
              f"({t.componenti})")
    rilevati, corretti = attacchi["ritardo_s"].notna(), int(tratti["corretto"].sum())
    print(f"\nPer evento (tolleranza {TOLLERANZA} s)")
    print(f"  Event recall     {rilevati.sum()}/{len(attacchi)} su tutti gli attacchi")
    print(f"  Event precision  {corretti}/{len(tratti)} episodi corretti")
    if rilevati.any():
        print(f"  Ritardo          mediano {attacchi['ritardo_s'].median():.0f} s, "
              f"massimo {attacchi['ritardo_s'].max():.0f} s")
    print(f"  Estranei         {len(tratti) - corretti} episodi in "
          f"{len(allarme) / 60:.0f} minuti")

    base = f"test{test}"
    per_comp.assign(ensemble=allarme).to_csv(cartella / f"{base}_risultati.csv")
    attacchi.to_csv(cartella / f"{base}_attacchi.csv")
    tratti.to_csv(cartella / f"{base}_allarmi.csv", index=False)
    disegna(d, titolo, cartella / f"{base}.png")
    print(f"\nSalvati in {cartella}: {base}.png, {base}_risultati.csv, "
          f"{base}_attacchi.csv, {base}_allarmi.csv")
    return attacchi, tratti


def chiedi(domanda, opzioni):
    """Mostra un menu numerato e restituisce la chiave scelta."""
    print(f"\n{domanda}")
    chiavi = list(opzioni)
    for i, chiave in enumerate(chiavi, 1):
        print(f"  {i}) {opzioni[chiave]}")
    while True:
        try:
            risposta = input(f"Scelta [1-{len(chiavi)}]: ").strip()
        except EOFError:
            raise SystemExit("\nNessuna risposta: usa --test e --metodo.")
        if risposta.isdigit() and 1 <= int(risposta) <= len(chiavi):
            return chiavi[int(risposta) - 1]
        print("Scelta non valida.")


def main():
    parser = argparse.ArgumentParser(description="Valuta il rilevatore sui test")
    parser.add_argument("--test", type=int, choices=(1, 3, 4))
    parser.add_argument("--metodo", choices=("classico", "avanzato", "ensemble",
                                               "nominale", "ablation_rete"))
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati degli altri script")
    args = parser.parse_args()
    test = args.test or chiedi("Quale test?", {
        1: "Test 1 (phy_att_1, con le label del tank 1)",
        3: "Test 3 (phy_att_3, con l'elenco degli attacchi)",
        4: "Test 4 (phy_att_4, con l'elenco degli attacchi)"})
    metodi = {"classico": "Classico (orizzonte 10 s, soglia 99.5, persistenza 6)",
              "avanzato": "Avanzato (orizzonte 5 s, doppia soglia)"}
    if test == 3:
        metodi["ensemble"] = "Ensemble (avanzato + rete su T5 + regola pompa 6)"
    if test == 4:
        metodi["nominale"] = "Nominale (avanzato + controllo sui dati nominali)"
    if test in (3, 4):
        metodi["ablation_rete"] = "Ablation della rete (confronto tra le varianti)"
    metodo = args.metodo or chiedi("Quale metodo?", metodi)
    if metodo not in metodi:
        solo = {"ensemble": "3", "nominale": "4", "ablation_rete": "3 o 4"}[metodo]
        parser.error(f"il metodo {metodo} e' disponibile solo per il test {solo}")

    titolo = f"Test {test}, metodo {metodo}"
    cartella = args.output / "valutazione" / f"test{test}_{metodo}"
    if metodo == "ensemble":
        print(f"\n=== {titolo} ===")
        cartella.mkdir(parents=True, exist_ok=True)
        valuta_ensemble(args.output, cartella, test, titolo)
        return
    if metodo == "ablation_rete":
        from ablation_rete import valuta_ablation   # qui: importa questo modulo

        print(f"\n=== {titolo} ===")
        cartella.mkdir(parents=True, exist_ok=True)
        valuta_ablation(args.output, cartella, test, titolo)
        return

    if metodo == "classico":
        rete, soglie = args.output / "lstm_tank1.keras", args.output / "soglia.json"
        prima = "main.py e rilevatore.py"
    else:
        sens = args.output / "sensibilita"
        rete, soglie = sens / "lstm_h5.keras", sens / "avanzato" / "soglia.json"
        prima = "main.py e sensibilita.py"
    file_scaler = args.output / "scaler.csv"
    mancanti = [str(f) for f in (file_scaler, rete, soglie) if not f.exists()]
    if mancanti:
        raise SystemExit(f"Mancano: {', '.join(mancanti)}. Esegui prima {prima}.")
    p = json.loads(soglie.read_text(encoding="utf-8"))
    if p.get("metodo") != "percentile":
        raise SystemExit("soglia.json viene da una versione precedente: "
                         "riesegui rilevatore.py.")

    from tensorflow import keras       # importato qui: serve solo per prevedere

    modello = keras.models.load_model(rete)
    scaler = pd.read_csv(file_scaler, index_col=0)
    cartella.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {titolo} ===")
    if test == 1:
        valuta(modello, scaler, p, cartella, titolo)
    else:
        valuta_elenco(modello, scaler, p, cartella, test, titolo,
                      nominale=metodo == "nominale")


if __name__ == "__main__":
    main()
