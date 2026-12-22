"""
Ablation, componente 2: regola sulla pompa 6, ricavata dai dati nominali.

La pompa 6 sposta acqua da T7 a T8. Nel ciclo nominale si accende in due casi:
  - T8 vuoto e T7 pieno: inizia il travaso
  - T8 pieno: riaccensione, dopo una pausa di 1-2 secondi
Un MITM che falsifica T7 fa sbagliare il primo caso, in due modi:
  - troppo presto: la pompa parte a T8 vuoto con T7 sotto il minimo nominale
  - troppo tardi:  T7 sale oltre il massimo nominale

I limiti si ricavano da training e validation e si controllano sulla calibrazione.
I file di attacco non vengono letti qui.

Uso:  python regola_p6.py [--output CARTELLA]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from preprocessing import CARTELLA, OUTPUT, carica, dividi

DURATA = 10     # secondi di allarme dopo un'accensione sbagliata


def accensioni(X):
    """T7 e T8 un secondo prima di ogni accensione della pompa 6."""
    return X[["Tank_7", "Tank_8"]].shift(1)[X["Pump_6"].diff() == 1]


def ricava_regola(nominale):
    a = accensioni(nominale)
    # I due casi sono ben separati: T8 circa 0 oppure circa 500
    meta_t8 = (a["Tank_8"].min() + a["Tank_8"].max()) / 2
    t7 = a.loc[a["Tank_8"] < meta_t8, "Tank_7"]
    margine = t7.max() - t7.min()       # largo quanto la variabilita' nominale
    return {"meta_T8": float(meta_t8), "T7_min": float(t7.min() - margine),
            "T7_max": float(t7.max() + margine), "accensioni": len(t7)}


def applica_regola(X, regola):
    """Allarme per ogni secondo."""
    a = accensioni(X)
    presto = a.index[(a["Tank_8"] < regola["meta_T8"]) & (a["Tank_7"] < regola["T7_min"])]
    allarme = X["Tank_7"] > regola["T7_max"]
    for t in presto:
        allarme.loc[t:t + pd.Timedelta(seconds=DURATA - 1)] = True
    return allarme


def esegui_regola(output):
    """Ricava la regola, la controlla e la salva in output/ensemble."""
    cartella = output / "ensemble"
    cartella.mkdir(parents=True, exist_ok=True)

    parti = dividi(carica(CARTELLA / "phy_norm.csv"))
    regola = ricava_regola(pd.concat([parti["train"], parti["valid"]]))
    print(f"Da {regola['accensioni']} accensioni nominali a T8 vuoto "
          f"(T8 < {regola['meta_T8']:.0f}):\n  la pompa 6 deve partire con T7 >= "
          f"{regola['T7_min']:.0f}; T7 non deve superare {regola['T7_max']:.0f}")
    falsi = int(applica_regola(parti["calib"], regola).sum())
    print(f"Controllo sulla calibrazione: {falsi} secondi in allarme "
          f"su {len(parti['calib'])}")
    (cartella / "regola_p6.json").write_text(json.dumps(regola, indent=2),
                                             encoding="utf-8")
    print(f"Salvata in {cartella / 'regola_p6.json'}")


def main():
    parser = argparse.ArgumentParser(description="Regola nominale sulla pompa 6")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA")
    esegui_regola(parser.parse_args().output)


if __name__ == "__main__":
    main()
