"""
Rilevatore di anomalie sul tank 1: residuo, soglia e persistenza.
Stesso metodo dell'esercitazione 04_lstm (sezioni 8 e 9).

  1. residuo = | T1 reale - T1 previsto H secondi prima |
  2. soglia  = 99.5-esimo percentile del residuo sulla calibrazione
  3. allarme quando il residuo resta sopra la soglia per 6 campioni consecutivi

La soglia si calcola solo sulla calibrazione (cicli 10-12), dati normali mai
usati per addestrare la rete. I file di attacco non servono qui.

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
PERCENTILE = 99.5       # circa 5 campioni normali su 1000 sopra la soglia
PERSISTENZA = 6         # campioni consecutivi sopra la soglia (1 campione = 1 s)
MARGINE_ALTA = 1.2      # soglia alta = massimo sulla calibrazione x 1.2 (facoltativa)


def calcola_errori(modello, parte, std_livello, h=H, **colonne):
    """
    Errore (reale - previsto) in unita' del sensore, per istante previsto.
    colonne: livello e attuatori per crea_finestre, se diversi dal tank 1.
    """
    L = modello.input_shape[1]
    X, y = crea_finestre(parte, L, h=h, **colonne)
    previsto = modello.predict(X, verbose=0).ravel()
    # il primo istante previsto e' L - 1 + h: prima non c'e' residuo
    return pd.Series((y - previsto) * std_livello, index=parte.index[L - 1 + h:],
                     name="errore")


def calcola_allarme(residuo, soglia, persistenza=PERSISTENZA, soglia_alta=None):
    """
    Vero quando gli ultimi `persistenza` residui superano tutti la soglia.
    Se c'e' anche una soglia alta, basta un solo residuo che la supera.
    """
    residuo = pd.Series(residuo)
    allarme = (residuo > soglia).astype(int).rolling(persistenza).sum() == persistenza
    if soglia_alta is not None:
        allarme = allarme | (residuo > soglia_alta)
    return allarme


def calibra(residuo, finestra, h=H, persistenza=PERSISTENZA, doppia_soglia=False):
    """Parametri dell'allarme, ricavati dal residuo sulla calibrazione."""
    return {"metodo": "percentile", "finestra": finestra, "orizzonte": h,
            "percentile": PERCENTILE, "persistenza": persistenza,
            "soglia": float(np.percentile(residuo, PERCENTILE)),
            "soglia_alta": float(residuo.max() * MARGINE_ALTA) if doppia_soglia else None}


def numero_ciclo(parte):
    """Ciclo di ogni istante: ne inizia uno quando si accende la pompa 2."""
    return (parte["Pump_2"].diff() == 1).cumsum()


def prova_a_rotazione(residuo, cicli):
    """Soglia calcolata su tutti i cicli tranne uno, provata su quello escluso."""
    righe = []
    for escluso in cicli.unique():
        prova = residuo[cicli == escluso]
        soglia = np.percentile(residuo[cicli != escluso], PERCENTILE)
        righe.append({"ciclo_escluso": escluso, "secondi": len(prova),
                      "soglia": soglia, "residuo_max": prova.max(),
                      "sopra_soglia": int((prova > soglia).sum()),
                      "in_allarme": int(calcola_allarme(prova, soglia).sum())})
    return pd.DataFrame(righe)


def grafico_residuo(residuo, soglia, inizio, percorso):
    secondi = (residuo.index - inizio).total_seconds()
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(secondi, residuo, lw=0.9, color="#243447", label="residuo")
    ax.axhline(soglia, color="#D96528", ls="--", label=f"soglia = {soglia:.1f}")
    ax.set_xlabel("secondi dall'inizio della calibrazione")
    ax.set_ylabel("|reale − previsto|")
    ax.set_title("Residuo sulla calibrazione", loc="left")
    ax.grid(alpha=0.3)
    ax.legend()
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

    print("=== 1. Residuo sulla calibrazione ===")
    residuo = calcola_errori(modello, calib, std_livello).abs().rename("residuo")
    print(f"{len(residuo)} secondi, mediana {residuo.median():.2f}, "
          f"massimo {residuo.max():.2f}")

    print("\n=== 2. Prova a rotazione ===")
    cicli = numero_ciclo(calib).loc[residuo.index]
    cicli = cicli - cicli.iloc[0] + 1
    rotazione = prova_a_rotazione(residuo, cicli)
    print(rotazione.round(1).to_string(index=False))
    totale = rotazione["secondi"].sum()
    for colonna, testo in (("sopra_soglia", "Sopra la soglia"),
                           ("in_allarme", "In allarme, con persistenza")):
        n = rotazione[colonna].sum()
        print(f"{testo}: {n} secondi su {totale} ({n / totale:.1%})")

    print("\n=== 3. Soglia finale (tutti i cicli) ===")
    parametri = calibra(residuo, modello.input_shape[1])
    soglia = parametri["soglia"]
    allarme = calcola_allarme(residuo, soglia)
    print(f"{PERCENTILE} percentile -> SOGLIA {soglia:.2f}")
    print(f"Sulla calibrazione: {(residuo > soglia).sum()} secondi sopra la soglia, "
          f"{allarme.sum()} in allarme con persistenza {PERSISTENZA}")

    (cartella / "soglia.json").write_text(json.dumps(parametri, indent=2),
                                          encoding="utf-8")
    pd.DataFrame({"residuo": residuo, "allarme": allarme}).to_csv(
        cartella / "residuo_calibrazione.csv")
    grafico_residuo(residuo, soglia, calib.index[0],
                    cartella / "residuo_calibrazione.png")
    print(f"Salvati in {cartella}: soglia.json, residuo_calibrazione.csv e .png")


if __name__ == "__main__":
    main()
