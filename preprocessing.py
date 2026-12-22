"""
Preprocessing di phy_norm.csv per il rilevatore di anomalie sul tank 1.

Ordine dei passi:
  1. lettura
  2. split in ordine di tempo, per cicli interi
  3. rimozione delle variabili costanti   (decise SOLO sul training)
  4. correlazione con grafici             (calcolata SOLO sul training)
  5. normalizzazione                      (media e std SOLO dal training)

Uso:  py preprocessing.py
I risultati finiscono nella cartella "output".
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

CARTELLA = Path(__file__).resolve().parent
OUTPUT = CARTELLA / "output"

# Ultimo ciclo di ogni parte: training 1-7, validation 8-9, calibrazione 10-12
FINE_TRAIN = 7
FINE_VALID = 9

BLU, ROSSO = "#2a78d6", "#e34948"
MAPPA = LinearSegmentedColormap.from_list("blu_rosso", [BLU, "#f0efec", ROSSO])


def carica(percorso):
    """Legge un CSV del dataset; pompe e valvole diventano 0/1."""
    with open(percorso, "rb") as f:
        inizio = f.read(2)
    codifica = "utf-16" if inizio == b"\xff\xfe" else "utf-8-sig"
    df = pd.read_csv(percorso, encoding=codifica)
    tempo = pd.to_datetime(df["Time"], format="%d/%m/%Y %H:%M:%S")
    # Label e Label_n non sono misure dell'impianto: non vanno usate come input
    X = df.drop(columns=["Time", "Label_n", "Label"]).astype(float)
    X.index = tempo
    return X


def dividi(X):
    """Split temporale. Un nuovo ciclo inizia quando si accende la pompa 2."""
    accensione = (X["Pump_2"].diff() == 1).cumsum()
    ciclo = accensione.clip(lower=1)      # i primi secondi vanno nel ciclo 1
    return {
        "train": X[ciclo <= FINE_TRAIN],
        "valid": X[(ciclo > FINE_TRAIN) & (ciclo <= FINE_VALID)],
        "calib": X[ciclo > FINE_VALID],
    }


def normalizza(X, media, std):
    """Applica media e std del training. Pompe e valvole restano 0/1."""
    Z = X.copy()
    Z[media.index] = (X[media.index] - media) / std
    return Z


def grafico_matrice(corr, percorso):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(corr, cmap=MAPPA, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    # linee chiare per separare le celle
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="correlazione")
    ax.set_title("Correlazione tra le variabili non costanti (training)", loc="left")
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def grafico_variazione(corr, percorso):
    corr = corr.sort_values()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(corr.index, corr, height=0.65,
            color=[ROSSO if v > 0 else BLU for v in corr])
    for i, v in enumerate(corr):
        ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color="#444444")
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("correlazione (positiva: T1 sale, negativa: T1 scende)")
    ax.set_title("Correlazione con la variazione di Tank_1 al secondo (training)",
                 loc="left")
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def esegui_preprocessing():
    """Esegue tutti i passi; restituisce le parti normalizzate, media e std."""
    OUTPUT.mkdir(exist_ok=True)

    # 1. Lettura
    X = carica(CARTELLA / "phy_norm.csv")
    print(f"phy_norm: {X.shape[0]} righe, {X.shape[1]} variabili")

    # 2. Split
    parti = dividi(X)
    for nome, p in parti.items():
        print(f"  {nome}: {len(p)} righe, {p.index[0]:%H:%M:%S} - {p.index[-1]:%H:%M:%S}")

    # 3. Variabili costanti
    train = parti["train"]
    costanti = list(train.columns[train.nunique() == 1])
    print(f"\nVariabili costanti rimosse ({len(costanti)}): {', '.join(costanti)}")
    parti = {nome: p.drop(columns=costanti) for nome, p in parti.items()}
    train = parti["train"]
    print(f"Variabili rimaste: {train.shape[1]}")

    # 4. Correlazione (la normalizzazione non la cambia)
    grafico_matrice(train.corr(), OUTPUT / "correlazione_matrice.png")
    variazione = train["Tank_1"].shift(-1) - train["Tank_1"]
    corr_var = train.drop(columns="Tank_1").corrwith(variazione)
    grafico_variazione(corr_var, OUTPUT / "correlazione_variazione_T1.png")
    print("\nCorrelazione con la variazione di Tank_1:")
    print(corr_var.sort_values(key=abs, ascending=False).round(2).to_string())

    # 5. Normalizzazione delle sole variabili non binarie
    continue_ = [c for c in train.columns if not c.startswith(("Pump_", "Valv_"))]
    media, std = train[continue_].mean(), train[continue_].std()
    pd.DataFrame({"media": media, "std": std}).to_csv(OUTPUT / "scaler.csv")
    parti = {nome: normalizza(p, media, std) for nome, p in parti.items()}
    for nome, p in parti.items():
        p.to_csv(OUTPUT / f"{nome}_norm.csv")

    print(f"\nFile salvati in: {OUTPUT}")
    return parti, media, std


if __name__ == "__main__":
    esegui_preprocessing()
    plt.show()
