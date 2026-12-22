"""
Pipeline del rilevatore di anomalie sul tank 1.

  1. preprocessing         (preprocessing.py)
  2. scelta della finestra (scelta_finestra.py)
  3. creazione delle finestre definitive
  Da aggiungere: modello LSTM, soglia, valutazione sui file di attacco.

Uso:
  python main.py                  confronta le finestre e sceglie (serve TensorFlow)
  python main.py --finestra 30    salta il confronto e usa 30 secondi
"""
import argparse

import numpy as np

from preprocessing import OUTPUT, esegui_preprocessing
from scelta_finestra import LIVELLO, crea_finestre, esegui_scelta


def main():
    parser = argparse.ArgumentParser(description="Pipeline LSTM per il tank 1")
    parser.add_argument("--finestra", type=int, metavar="SECONDI",
                        help="usa questa finestra senza fare il confronto")
    args = parser.parse_args()

    print("=== 1. Preprocessing ===")
    parti, media, std = esegui_preprocessing()

    print("\n=== 2. Scelta della finestra ===")
    if args.finestra:
        L = args.finestra
        print(f"Finestra impostata a mano: {L} s")
    else:
        L = esegui_scelta(parti["train"], parti["valid"], std[LIVELLO])

    print("\n=== 3. Finestre definitive ===")
    dati = {}
    for nome, parte in parti.items():
        X, y = crea_finestre(parte, L)
        dati[f"X_{nome}"], dati[f"y_{nome}"] = X, y
        print(f"  {nome}: X {X.shape}, y {y.shape}")
    np.savez_compressed(OUTPUT / "finestre.npz", L=L, **dati)
    print(f"Salvate in: {OUTPUT / 'finestre.npz'}")


if __name__ == "__main__":
    main()
