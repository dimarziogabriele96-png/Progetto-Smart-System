"""
Finestre per la LSTM e scelta della loro lunghezza.

La rete legge L secondi di storia e prevede di quanto cambiera' il livello di
T1 nei prossimi H secondi, conoscendo i comandi di pompe e valvola.

La lunghezza si sceglie SOLO con training e validation: calibrazione e file di
attacco non vengono mai usati qui.

Uso:  python scelta_finestra.py      (dopo preprocessing.py; serve TensorFlow)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import OUTPUT

LIVELLO = "Tank_1"
ATTUATORI = ["Pump_2", "Pump_4", "Valv_18"]
H = 10                          # secondi in avanti da prevedere

FINESTRE = [15, 30, 60, 120]    # lunghezze da confrontare, in secondi
SEMI = [0, 1, 2]                # ogni prova e' ripetuta con 3 semi casuali
TOLLERANZA = 0.05               # errori entro il 5% dal migliore = equivalenti


def crea_finestre(df, L, storia=None, h=H, livello=LIVELLO, attuatori=ATTUATORI):
    """
    X: (esempi, L, 4) = livello passato + attuatori spostati avanti di h secondi
    y: (esempi,)      = livello(t+h) - livello(t)

    storia: secondi da saltare all'inizio (almeno L). Usare lo stesso valore per
    finestre diverse permette di confrontarle sugli stessi istanti.
    livello, attuatori: colonne da usare (predefinite: quelle del tank 1).
    """
    storia = storia or L
    if storia < L:
        raise ValueError("storia deve essere almeno L")
    liv = df[livello].to_numpy("float32")
    att = df[attuatori].to_numpy("float32")
    istanti = range(storia - 1, len(df) - h)
    X = np.stack([
        np.column_stack([liv[t-L+1 : t+1], att[t-L+1+h : t+1+h]])
        for t in istanti])
    y = np.array([liv[t+h] - liv[t] for t in istanti])
    return X, y


def addestra(X_train, y_train, X_valid, y_valid, seme=0):
    """LSTM(32) + Dense(1), fermata quando la validation non migliora piu'."""
    from tensorflow import keras       # importato qui: serve solo per addestrare

    keras.backend.clear_session()
    keras.utils.set_random_seed(seme)
    modello = keras.Sequential([
        keras.layers.Input(shape=X_train.shape[1:]),
        keras.layers.LSTM(32),
        keras.layers.Dense(1),
    ])
    modello.compile(optimizer="adam", loss="mse")
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True)
    storico = modello.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=150, batch_size=64, callbacks=[stop], verbose=0)
    return modello, storico


def confronta_finestre(train, valid, std_livello):
    """Errore di validation per ogni finestra e seme, in unita' del sensore."""
    storia = max(FINESTRE)
    righe = []
    for L in FINESTRE:
        X_train, y_train = crea_finestre(train, L, storia)
        X_valid, y_valid = crea_finestre(valid, L, storia)
        for seme in SEMI:
            modello, storico = addestra(X_train, y_train, X_valid, y_valid, seme)
            previsto = modello.predict(X_valid, verbose=0).ravel()
            errore = (y_valid - previsto) * std_livello
            righe.append({
                "finestra": L, "seme": seme,
                "rmse": np.sqrt(np.mean(errore ** 2)),
                "mae": np.mean(np.abs(errore)),
                "epoche": len(storico.history["loss"]),
            })
            print(f"  finestra {L:>3} s, seme {seme}: "
                  f"RMSE {righe[-1]['rmse']:.1f}, MAE {righe[-1]['mae']:.1f}, "
                  f"{righe[-1]['epoche']} epoche", flush=True)
    return pd.DataFrame(righe)


def scegli(prove):
    """La finestra piu' corta con RMSE medio entro la tolleranza dal migliore."""
    media = prove.groupby("finestra")["rmse"].mean()
    return int(media[media <= media.min() * (1 + TOLLERANZA)].index.min())


def grafico_finestre(prove, scelta, percorso):
    media = prove.groupby("finestra")["rmse"].mean()
    x = {L: i for i, L in enumerate(media.index)}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(prove["finestra"].map(x), prove["rmse"], s=40, color="#9a9a96",
               label="singola prova")
    ax.plot(range(len(media)), media, color="#2a78d6", linewidth=2, marker="o",
            markersize=8, label="media dei 3 semi")
    ax.set_xticks(range(len(media)), [f"{L} s" for L in media.index])
    ax.set_ylim(0, prove["rmse"].max() * 1.2)
    ax.grid(axis="y", color="#e6e6e3")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("lunghezza della finestra")
    ax.set_ylabel("RMSE di validation (unità del sensore)")
    ax.set_title(f"Scelta della finestra: {scelta} s", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def esegui_scelta(train, valid, std_livello):
    """Confronta le finestre, salva tabella e grafico, restituisce la scelta."""
    prove = confronta_finestre(train, valid, std_livello)
    prove.to_csv(OUTPUT / "scelta_finestra.csv", index=False)
    scelta = scegli(prove)
    grafico_finestre(prove, scelta, OUTPUT / "scelta_finestra.png")
    print("\nMedia dei semi:")
    print(prove.groupby("finestra")[["rmse", "mae"]].mean().round(1).to_string())
    print(f"\nFinestra scelta: {scelta} s")
    return scelta


if __name__ == "__main__":
    scaler = pd.read_csv(OUTPUT / "scaler.csv", index_col=0)
    esegui_scelta(pd.read_csv(OUTPUT / "train_norm.csv"),
                  pd.read_csv(OUTPUT / "valid_norm.csv"),
                  scaler.loc[LIVELLO, "std"])
    plt.show()
