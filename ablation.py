"""
Ablation: quali attacchi si rilevano aggiungendo componenti alla rete su T1.

  T1      rete proposta sul tank 1    (sensibilita.py)
  T5      LSTM sul tank 5             (rete_t5.py)
  regola  logica della pompa 6        (regola_p6.py)
L'ensemble da' l'allarme quando lo da' almeno un componente.

Qui non si tara nulla: pesi, soglie e regola vengono solo dai dati nominali.
Un attacco e' rilevato da un componente solo se quel componente puo' vederne
l'effetto (VISIBILI): gli altri allarmi contano come estranei agli attacchi.

Se la rete su T5 o la regola non ci sono ancora, vengono create qui (la prima volta
serve un minuto o due); poi si riusano.

Uso (dopo main.py e sensibilita.py; serve TensorFlow):
  python ablation.py                 test 3
  python ablation.py --test 4        verifica sul test 4
  python ablation.py --riaddestra    rifa' la rete su T5 e la regola
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from preprocessing import CARTELLA, OUTPUT, carica, normalizza
from regola_p6 import applica_regola, esegui_regola
from rete_t5 import COLONNE, esegui_rete_t5
from rilevatore import calcola_allarme, calcola_errori
from scelta_finestra import LIVELLO
from valutazione import (ARANCIO, ROSSO, SCURO, TOLLERANZA, associa, elenco_attacchi,
                         episodi)

# Attacchi con un effetto sui segnali di ogni componente. E' un giudizio sui dati
# grezzi, non sugli allarmi. Per T1 si usa visibile_T1 di valutazione.py.
VISIBILI = {
    3: {"T5": [1, 2, 3, 5], "regola": [6]},
    4: {"T5": [6, 8, 10], "regola": [11]},
}
VARIANTI = {
    "solo T1 (proposta)": ["T1"],
    "solo T5": ["T5"],
    "solo regola": ["regola"],
    "T1 + T5": ["T1", "T5"],
    "T1 + regola": ["T1", "regola"],
    "ensemble completo": ["T1", "T5", "regola"],
}


def residuo_e_allarme(rete, p, Z, std, **colonne):
    residuo = calcola_errori(rete, Z, std, p["orizzonte"], **colonne).abs()
    return residuo, calcola_allarme(residuo, p["soglia"], p["persistenza"],
                                    p["soglia_alta"])


def valuta_componente(attacchi, allarme, visibili):
    """Ritardo per attacco rilevato e serie dei soli allarmi estranei agli attacchi."""
    attacchi = attacchi.assign(visibile_T1=attacchi.index.isin(visibili))
    esiti, tratti = associa(attacchi, allarme)
    estranei = pd.Series(False, index=allarme.index)
    for t in tratti[tratti["esito"] != "durante"].itertuples():
        estranei.loc[t.inizio:t.fine] = allarme.loc[t.inizio:t.fine]
    return esiti.loc[esiti["esito"] == "allarme", "ritardo_s"], estranei


def confronta(ritardi, estranei, n_attacchi):
    righe = []
    for nome, comp in VARIANTI.items():
        r = pd.concat([ritardi[c] for c in comp]).groupby(level=0).min()
        falsi = pd.concat([estranei[c] for c in comp], axis=1).any(axis=1)
        righe.append({"variante": nome, "rilevati": f"{len(r)}/{n_attacchi}",
                      "attacchi": " ".join(map(str, r.index)),
                      "ritardo_mediano_s": r.median(),
                      "episodi_estranei": len(episodi(falsi, TOLLERANZA))})
    return pd.DataFrame(righe)


def grafico(X, residuo, p, regola, allarmi, attacchi, titolo, percorso):
    minuti = lambda t: (t - X.index[0]).total_seconds() / 60
    fig, (t5, res, t7, acc) = plt.subplots(4, 1, figsize=(13, 10), sharex=True,
                                           height_ratios=[2, 2, 2, 1.3])
    t5.plot(minuti(X.index), X["Tank_5"], color=SCURO)
    t5.set_ylabel("livello di T5")
    t5.set_title(titolo, loc="left")
    res.plot(minuti(residuo.index), residuo, lw=0.9, color=SCURO)
    res.axhline(p["soglia"], color=ARANCIO, ls="--", label="soglia")
    res.axhline(p["soglia_alta"], color=ROSSO, ls=":", label="soglia alta")
    res.set_ylabel("residuo di T5")
    t7.plot(minuti(X.index), X["Tank_7"], color=SCURO, label="T7")
    t7.fill_between(minuti(X.index), 0, X["Pump_6"] * regola["T7_max"], step="mid",
                    color=SCURO, alpha=0.12, lw=0, label="pompa 6 accesa")
    t7.axhspan(regola["T7_min"], regola["T7_max"], color=ARANCIO, alpha=0.3, lw=0,
               label="accensione nominale")
    t7.set_ylabel("livello di T7")
    for i, serie in enumerate(allarmi.values()):
        acc.broken_barh([(minuti(a), minuti(b) - minuti(a) + 1 / 60)
                         for a, b in episodi(serie)], (i - 0.35, 0.7), color=ARANCIO)
    acc.set_yticks(range(len(allarmi)), list(allarmi))
    acc.set_ylim(len(allarmi) - 0.5, -0.5)
    acc.set_ylabel("allarmi")
    acc.set_xlabel(f"minuti dalle {X.index[0]:%H:%M:%S}")
    for ax in (t5, res, t7, acc):
        for n, a in attacchi.iterrows():
            ax.axvspan(minuti(a["inizio"]), minuti(a["fine"]), color=ROSSO, alpha=0.15,
                       lw=0)
            ax.axvline(minuti(a["inizio"]), color=ROSSO, lw=0.8, alpha=0.6)
            if ax is t5:
                ax.text(minuti(a["inizio"]), 0.97, f" {n}", color=ROSSO, va="top",
                        transform=ax.get_xaxis_transform())
        ax.grid(alpha=0.3)
        ax.margins(x=0)
    for ax in (res, t7):
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    fig.align_ylabels()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def prepara(output, test, riaddestra=False):
    """
    Carica i componenti (creando quelli che mancano) e calcola i loro allarmi sul
    test. Usata anche da valutazione.py --metodo ensemble.
    """
    cartella, sens = output / "ensemble", output / "sensibilita"
    file = {"scaler": output / "scaler.csv", "rete T1": sens / "lstm_h5.keras",
            "soglie T1": sens / "proposta" / "soglia.json",
            "T5": cartella / "t5.json", "regola": cartella / "regola_p6.json"}
    mancanti = [str(file[n]) for n in ("scaler", "rete T1", "soglie T1")
                if not file[n].exists()]
    if mancanti:
        raise SystemExit(f"Mancano: {', '.join(mancanti)}. Esegui prima main.py "
                         "e sensibilita.py.")
    if riaddestra or not file["T5"].exists():
        print("=== Rete su T5 (un minuto o due) ===", flush=True)
        esegui_rete_t5(output)
    if riaddestra or not file["regola"].exists():
        print("=== Regola sulla pompa 6 ===")
        esegui_regola(output)

    from tensorflow import keras       # importato qui: serve solo per prevedere

    leggi = lambda f: json.loads(f.read_text(encoding="utf-8"))
    p1, t5, regola = leggi(file["soglie T1"]), leggi(file["T5"]), leggi(file["regola"])
    scaler = pd.read_csv(file["scaler"], index_col=0)
    X = carica(CARTELLA / f"phy_att_{test}.csv")
    Z = normalizza(X, scaler["media"], scaler["std"])
    attacchi = elenco_attacchi(test)
    visibili = {"T1": attacchi.index[attacchi["visibile_T1"]], **VISIBILI[test]}

    _, a1 = residuo_e_allarme(keras.models.load_model(file["rete T1"]), p1, Z,
                              scaler.loc[LIVELLO, "std"])
    reti5 = {p["seme"]: (p, *residuo_e_allarme(
        keras.models.load_model(cartella / p["file"]), p, Z,
        scaler.loc["Tank_5", "std"], **COLONNE)) for p in t5["reti"]}
    p5, residuo5, a5 = reti5[t5["scelto"]]
    # Stessi istanti per tutti: quelli in cui le reti danno una previsione
    allarmi = {"T1": a1, "T5": a5, "regola": applica_regola(X, regola).loc[a1.index]}

    ritardi, estranei = {}, {}
    for c, allarme in allarmi.items():
        ritardi[c], estranei[c] = valuta_componente(attacchi, allarme, visibili[c])
    return {"X": X, "attacchi": attacchi, "visibili": visibili, "allarmi": allarmi,
            "ritardi": ritardi, "estranei": estranei, "reti5": reti5,
            "scelto": t5["scelto"], "p5": p5, "residuo5": residuo5, "regola": regola,
            "cartella": cartella}


def disegna(d, titolo, percorso):
    grafico(d["X"], d["residuo5"], d["p5"], d["regola"], d["allarmi"], d["attacchi"],
            titolo, percorso)


def main():
    parser = argparse.ArgumentParser(description="Ablation dell'ensemble")
    parser.add_argument("--test", type=int, choices=(3, 4), default=3)
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA")
    parser.add_argument("--riaddestra", action="store_true",
                        help="rifa' la rete su T5 e la regola (es. dopo main.py)")
    args = parser.parse_args()
    d = prepara(args.output, args.test, args.riaddestra)
    attacchi, allarmi, visibili = d["attacchi"], d["allarmi"], d["visibili"]
    ritardi, estranei, cartella = d["ritardi"], d["estranei"], d["cartella"]

    print(f"=== Test {args.test}: ritardo in secondi per componente ===")
    per_attacco = pd.DataFrame(ritardi).reindex(attacchi.index)
    per_attacco.insert(0, "attacco", attacchi["attacco"])
    per_attacco["ensemble"] = per_attacco[list(allarmi)].min(axis=1)
    print(per_attacco.to_string(na_rep="-", float_format="%.0f"))

    print("\n=== Ablation ===")
    tabella = confronta(ritardi, estranei, len(attacchi))
    print(tabella.to_string(index=False, na_rep="-"))
    print("Allarmi estranei agli attacchi:")
    for c, serie in estranei.items():
        print(f"  {c}: " + (", ".join(f"{a:%H:%M:%S}-{b:%H:%M:%S}" for a, b in
                                      episodi(serie, TOLLERANZA)) or "nessuno"))

    print("\n=== La rete su T5 dipende dal seme? ===")
    for seme, (p, _, allarme) in d["reti5"].items():
        r, falsi = valuta_componente(attacchi, allarme, visibili["T5"])
        print(f"  seme {seme}{' (scelto)' if seme == d['scelto'] else ''}: attacchi "
              f"{', '.join(f'{n} ({s:.0f} s)' for n, s in r.items()) or 'nessuno'}; "
              f"{len(episodi(falsi, TOLLERANZA))} episodi estranei")

    base = f"test{args.test}"
    tabella.to_csv(cartella / f"{base}_ablation.csv", index=False)
    per_attacco.to_csv(cartella / f"{base}_ritardi.csv")
    disegna(d, f"Test {args.test}, ensemble: T5, T7 e allarmi", cartella / f"{base}.png")
    print(f"\nSalvati in {cartella}: {base}_ablation.csv, {base}_ritardi.csv, {base}.png")


if __name__ == "__main__":
    main()
