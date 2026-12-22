"""
Rilevatore di anomalie sul tank 1: punteggio e soglia di allarme.

  1. errore di previsione: e = T1 reale - T1 previsto H secondi prima
  2. normalizzazione:      z = (e - media) / std
  3. errore accumulato (CUSUM nei due versi):
         S+ = max(0, S+ + z - K)      livello piu' alto del previsto
         S- = max(0, S- - z - K)      livello piu' basso del previsto
         punteggio = max(S+, S-)
  4. allarme quando punteggio > soglia

Media, std e soglia si calcolano solo sulla calibrazione (cicli 10-12), dati
normali mai usati per addestrare la rete. I file di attacco non servono qui.

Uso (dopo main.py; serve TensorFlow):
  python rilevatore.py                      legge e scrive in output/
  python rilevatore.py --output CARTELLA    usa un'altra cartella
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import OUTPUT
from scelta_finestra import H, LIVELLO, crea_finestre

# --- Parametri ---------------------------------------------------------------
K = 1.0                 # errore tollerato ogni secondo, in deviazioni standard
MARGINE = 0.20          # soglia = massimo sulla calibrazione + 20%
TETTO = 2.0             # il punteggio si ferma a 2 volte la soglia


def calcola_errori(modello, parte, std_livello):
    """Errore (reale - previsto) in unita' del sensore, per istante previsto."""
    L = modello.input_shape[1]
    X, y = crea_finestre(parte, L)
    previsto = modello.predict(X, verbose=0).ravel()
    # il primo istante previsto e' L - 1 + H: prima non c'e' punteggio
    return pd.Series((y - previsto) * std_livello, index=parte.index[L - 1 + H:],
                     name="errore")


def cusum(z, k=K, tetto=np.inf):
    """Errore accumulato nei due versi; restituisce (S+, S-)."""
    piu, meno = np.zeros(len(z)), np.zeros(len(z))
    p = m = 0.0
    for i, v in enumerate(z):
        p = min(tetto, max(0.0, p + v - k))
        m = min(tetto, max(0.0, m - v - k))
        piu[i], meno[i] = p, m
    return piu, meno


def punteggio(errori, media, std, k=K, tetto=np.inf):
    z = (np.asarray(errori) - media) / std
    return np.maximum(*cusum(z, k, tetto))


def calibra(tratti, k=K, margine=MARGINE):
    """
    Media, std e soglia da uno o piu' tratti di errori normali.
    Il punteggio riparte da zero all'inizio di ogni tratto.
    """
    tutti = np.concatenate(tratti)
    media, std = float(tutti.mean()), float(tutti.std())
    massimo = max(punteggio(t, media, std, k).max() for t in tratti)
    return media, std, float(massimo * (1 + margine))


def numero_ciclo(parte):
    """Ciclo di ogni istante: ne inizia uno quando si accende la pompa 2."""
    return (parte["Pump_2"].diff() == 1).cumsum()


def prova_a_rotazione(errori, cicli):
    """Soglia calcolata su tutti i cicli tranne uno, provata su quello escluso."""
    tratti = {c: e.to_numpy() for c, e in errori.groupby(cicli)}
    righe = []
    for escluso, prova in tratti.items():
        media, std, soglia = calibra([t for c, t in tratti.items() if c != escluso])
        s = punteggio(prova, media, std, tetto=TETTO * soglia)
        righe.append({"ciclo_escluso": escluso, "secondi": len(prova),
                      "soglia": soglia, "punteggio_max": s.max(),
                      "secondi_in_allarme": int((s > soglia).sum())})
    return pd.DataFrame(righe)


def grafico_punteggio(errori, s, soglia, inizio, percorso):
    secondi = (errori.index - inizio).total_seconds()
    fig, (sopra, sotto) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    sopra.plot(secondi, errori, color="#9a9a96", linewidth=1.2)
    sopra.axhline(0, color="#888888", linewidth=0.8)
    sopra.set_ylabel("reale − previsto\n(unità del sensore)")
    sopra.set_title("Errori e punteggio sulla calibrazione", loc="left")
    sotto.plot(secondi, s, color="#2a78d6", linewidth=1.5, label="punteggio")
    sotto.axhline(soglia, color="#e34948", linewidth=1.5, linestyle="--",
                  label=f"soglia = {soglia:.1f}")
    sotto.set_ylim(0, soglia * 1.35)
    sotto.set_ylabel("errore accumulato")
    sotto.set_xlabel("secondi dall'inizio della calibrazione")
    sotto.legend(frameon=False, ncols=2, loc="upper right")
    for ax in (sopra, sotto):
        ax.grid(axis="y", color="#e6e6e3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.align_ylabels()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Calibra il rilevatore sul tank 1")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati di main.py")
    cartella = parser.parse_args().output

    nomi = ("calib_norm.csv", "scaler.csv", "lstm_tank1.keras")
    mancanti = [n for n in nomi if not (cartella / n).exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {cartella}: {', '.join(mancanti)}. "
                         "Esegui prima main.py.")

    from tensorflow import keras       # importato qui: serve solo per prevedere

    modello = keras.models.load_model(cartella / "lstm_tank1.keras")
    calib = pd.read_csv(cartella / "calib_norm.csv", index_col=0, parse_dates=True)
    std_livello = pd.read_csv(cartella / "scaler.csv", index_col=0).loc[LIVELLO, "std"]

    print("=== 1. Errori sulla calibrazione ===")
    errori = calcola_errori(modello, calib, std_livello)
    print(f"{len(errori)} secondi, RMSE {np.sqrt((errori ** 2).mean()):.1f}, "
          f"errore massimo {errori.abs().max():.1f}")

    print("\n=== 2. Prova a rotazione ===")
    cicli = numero_ciclo(calib).loc[errori.index]
    cicli = cicli - cicli.iloc[0] + 1
    rotazione = prova_a_rotazione(errori, cicli)
    print(rotazione.round(1).to_string(index=False))
    falsi, totale = rotazione["secondi_in_allarme"].sum(), rotazione["secondi"].sum()
    print(f"Falsi allarmi: {falsi} secondi su {totale} ({falsi / totale:.1%})")

    print("\n=== 3. Soglia finale (tutti i cicli) ===")
    media, std, soglia = calibra([errori.to_numpy()])
    s = punteggio(errori, media, std)
    print(f"media errori {media:.2f}, std {std:.2f}, K {K}")
    print(f"punteggio massimo {s.max():.2f} + {MARGINE:.0%} -> SOGLIA {soglia:.2f}")

    parametri = {"finestra": modello.input_shape[1], "orizzonte": H,
                 "media": media, "std": std, "k": K, "margine": MARGINE,
                 "soglia": soglia, "tetto": TETTO * soglia}
    (cartella / "soglia.json").write_text(json.dumps(parametri, indent=2),
                                          encoding="utf-8")
    pd.DataFrame({"errore": errori, "punteggio": s}).to_csv(
        cartella / "punteggio_calibrazione.csv")
    grafico_punteggio(errori, s, soglia, calib.index[0],
                      cartella / "punteggio_calibrazione.png")
    print(f"Salvati in {cartella}: soglia.json, punteggio_calibrazione.csv e .png")


if __name__ == "__main__":
    main()
