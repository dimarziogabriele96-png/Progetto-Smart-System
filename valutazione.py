"""
Valutazione del rilevatore sul test 1 (phy_att_1.csv con label_1.csv).

Usa il modello, la normalizzazione e la soglia gia' fissati sui dati normali:
qui non si addestra e non si tara nulla.

Metriche (dal PDF del corso, "Performance evaluation"):
  per campione: matrice di confusione, precision, recall, FPR, F1, accuracy
  per evento:   event recall, ritardo, event precision, falsi allarmi al giorno

Uso (dopo main.py e rilevatore.py; serve TensorFlow):
  python valutazione.py                      legge e scrive in output/
  python valutazione.py --output CARTELLA    usa un'altra cartella
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import CARTELLA, OUTPUT, carica, normalizza
from rilevatore import calcola_allarme, calcola_errori
from scelta_finestra import LIVELLO

# Un valore anomalo resta in memoria per finestra + orizzonte = 30 + 10 secondi.
# Un allarme entro questo tempo dalla fine dell'evento e' attribuito all'evento;
# allarmi piu' vicini di cosi' formano un solo episodio.
TOLLERANZA = 40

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


def grafico_test(r, soglia, eventi, titolo, percorso, soglia_alta=None):
    """Livello, residuo con soglia e allarmi; bande rosse = anomalie vere."""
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
                       label="anomalia vera" if i == 0 and ax is livello else None)
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.margins(x=0)
    livello.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    residuo.legend(loc="upper right")
    fig.align_ylabels()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def valuta(modello, scaler, p, cartella, titolo="Test 1"):
    """
    Valuta sul test 1 un modello con i parametri di allarme p, stampa le metriche
    e salva grafici e tabelle in cartella. Restituisce risultati e metriche.
    """
    X = carica(CARTELLA / "phy_att_1.csv")
    # Normalizzazione con media e std del training
    errori = calcola_errori(modello, normalizza(X, scaler["media"], scaler["std"]),
                            scaler.loc[LIVELLO, "std"], p["orizzonte"])
    alta = p.get("soglia_alta")
    r = pd.DataFrame({"reale": X[LIVELLO].loc[errori.index], "errore": errori})
    r["previsto"] = r["reale"] - r["errore"]
    r["residuo"] = errori.abs()
    r["allarme"] = calcola_allarme(r["residuo"], p["soglia"], p["persistenza"], alta)

    # Unione per orario: i due file non hanno le stesse righe
    r = r.join(carica_etichette(CARTELLA / "label_1.csv").rename("vero"), how="inner")
    print(f"{len(X)} secondi nel file, {len(r)} valutati (con residuo ed etichetta), "
          f"soglia {p['soglia']:.2f}, persistenza {p['persistenza']}"
          + (f", soglia alta {alta:.2f}" if alta is not None else "") + "\n")

    m = metriche_campione(r["vero"], r["allarme"])
    eventi, allarmi = metriche_evento(r["vero"] == 1, r["allarme"])
    stampa_risultati(m, eventi, allarmi, len(r))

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


def main():
    parser = argparse.ArgumentParser(description="Valuta il rilevatore sul test 1")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati di main.py e rilevatore.py")
    cartella = parser.parse_args().output
    nomi = ("scaler.csv", "lstm_tank1.keras", "soglia.json")
    mancanti = [n for n in nomi if not (cartella / n).exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {cartella}: {', '.join(mancanti)}. "
                         "Esegui prima main.py e rilevatore.py.")

    from tensorflow import keras       # importato qui: serve solo per prevedere

    modello = keras.models.load_model(cartella / "lstm_tank1.keras")
    p = json.loads((cartella / "soglia.json").read_text(encoding="utf-8"))
    if p.get("metodo") != "percentile":
        raise SystemExit("soglia.json viene da una versione precedente: "
                         "riesegui rilevatore.py.")
    scaler = pd.read_csv(cartella / "scaler.csv", index_col=0)

    print("=== Test 1: phy_att_1 ===")
    valuta(modello, scaler, p, cartella)


if __name__ == "__main__":
    main()
