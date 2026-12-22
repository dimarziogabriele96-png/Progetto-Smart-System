"""
Pipeline del rilevatore di anomalie sul tank 1.

  1. preprocessing                       (preprocessing.py)
  2. lunghezza della finestra            (modello.py, oppure scelta_finestra.py)
  3. creazione delle finestre definitive
  4. addestramento della LSTM finale     (modello.py)
  Da aggiungere: soglia, valutazione sui file di attacco.

Uso (serve TensorFlow):
  python main.py                  usa la finestra predefinita (30 secondi)
  python main.py --finestra 60    usa 60 secondi
  python main.py --scegli         confronta le finestre e usa la migliore
  python main.py --gia-divisi     riusa i file di output/ senza rifare lo split
"""
import argparse

import numpy as np
import pandas as pd

from modello import FINESTRA, esegui_addestramento
from preprocessing import OUTPUT, esegui_preprocessing
from scelta_finestra import LIVELLO, crea_finestre, esegui_scelta


def carica_divisi():
    """Rilegge le parti gia' normalizzate e lo scaler salvati in output/."""
    nomi = ("train", "valid", "calib")
    percorsi = [OUTPUT / "scaler.csv"] + [OUTPUT / f"{n}_norm.csv" for n in nomi]
    mancanti = [p.name for p in percorsi if not p.exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {OUTPUT}: {', '.join(mancanti)}. "
                         "Esegui prima main.py senza --gia-divisi.")
    scaler = pd.read_csv(percorsi[0], index_col=0)
    parti = {n: pd.read_csv(p, index_col=0, parse_dates=True)
             for n, p in zip(nomi, percorsi[1:])}
    for nome, parte in parti.items():
        print(f"  {nome}: {len(parte)} righe")
    return parti, scaler["media"], scaler["std"]


def main():
    parser = argparse.ArgumentParser(description="Pipeline LSTM per il tank 1")
    gruppo = parser.add_mutually_exclusive_group()
    gruppo.add_argument("--finestra", type=int, metavar="SECONDI", default=FINESTRA,
                        help=f"lunghezza della finestra (predefinita: {FINESTRA})")
    gruppo.add_argument("--scegli", action="store_true",
                        help="confronta le finestre e usa la migliore")
    parser.add_argument("--gia-divisi", action="store_true",
                        help="riusa i file gia' divisi in output/")
    args = parser.parse_args()
    if args.finestra < 1:
        parser.error("--finestra deve essere almeno 1")

    if args.gia_divisi:
        print("=== 1. File gia' divisi ===")
        parti, media, std = carica_divisi()
    else:
        print("=== 1. Preprocessing ===")
        parti, media, std = esegui_preprocessing()

    print("\n=== 2. Lunghezza della finestra ===")
    if args.scegli:
        L = esegui_scelta(parti["train"], parti["valid"], std[LIVELLO])
    else:
        L = args.finestra
        print(f"Finestra: {L} s")

    print("\n=== 3. Finestre definitive ===")
    dati = {}
    for nome, parte in parti.items():
        X, y = crea_finestre(parte, L)
        dati[f"X_{nome}"], dati[f"y_{nome}"] = X, y
        print(f"  {nome}: X {X.shape}, y {y.shape}")
    np.savez_compressed(OUTPUT / "finestre.npz", L=L, **dati)
    print(f"Salvate in: {OUTPUT / 'finestre.npz'}")

    print("\n=== 4. Addestramento della LSTM ===")
    esegui_addestramento(dati, media[LIVELLO], std[LIVELLO])


if __name__ == "__main__":
    main()
