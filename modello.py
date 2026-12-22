"""
LSTM finale per il tank 1.

Legge L secondi di storia e prevede di quanto cambiera' il livello di T1 nei
prossimi H secondi. Si addestra solo sul training; la validation serve per
l'early stopping e per dimezzare il learning rate. Calibrazione e file di
attacco non vengono mai usati qui.

Viene chiamato da main.py (serve TensorFlow).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import OUTPUT
from scelta_finestra import H

# --- Parametri ---------------------------------------------------------------
FINESTRA = 30               # secondi di storia letti dalla rete
UNITA = 32                  # unita' della LSTM
LEARNING_RATE = 1e-3        # valore iniziale per Adam
BATCH = 64
EPOCHE_MAX = 200            # di solito l'early stopping ferma prima
FATTORE_LR = 0.5            # dimezza il learning rate...
PAZIENZA_LR = 5             # ...dopo 5 epoche senza miglioramenti
LR_MINIMO = 1e-5
PAZIENZA_STOP = 15          # deve essere maggiore di PAZIENZA_LR
SEME = 0

FILE_MODELLO = OUTPUT / "lstm_tank1.keras"


def crea_modello(forma_ingresso):
    """LSTM + Dense(1), compilata con Adam e MSE."""
    from tensorflow import keras       # importato qui: serve solo per addestrare

    modello = keras.Sequential([
        keras.layers.Input(shape=forma_ingresso),
        keras.layers.LSTM(UNITA),
        keras.layers.Dense(1),
    ])
    modello.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                    loss="mse")
    return modello


def addestra_finale(X_train, y_train, X_valid, y_valid, verbose=2, seme=SEME):
    """Restituisce il modello con i pesi migliori e lo storico per epoca."""
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seme)
    modello = crea_modello(X_train.shape[1:])
    if verbose:
        modello.summary()
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=FATTORE_LR, patience=PAZIENZA_LR,
            min_delta=0, min_lr=LR_MINIMO, verbose=min(verbose, 1)),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PAZIENZA_STOP,
            restore_best_weights=True, verbose=min(verbose, 1)),
    ]
    storico = modello.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=EPOCHE_MAX, batch_size=BATCH, callbacks=callbacks, verbose=verbose)
    tabella = pd.DataFrame(storico.history)
    tabella.index = pd.RangeIndex(1, len(tabella) + 1, name="epoca")
    return modello, tabella


def rmse(errore):
    return float(np.sqrt(np.mean(errore ** 2)))


def grafico_storico(tabella, percorso):
    migliore = tabella["val_loss"].idxmin()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tabella.index, tabella["loss"], color="#9a9a96", linewidth=2,
            label="training")
    ax.plot(tabella.index, tabella["val_loss"], color="#2a78d6", linewidth=2,
            label="validation")
    ax.axvline(migliore, color="#888888", linewidth=0.8, linestyle="--",
               label=f"pesi salvati (epoca {migliore})")
    ax.set_yscale("log")
    ax.grid(axis="y", color="#e6e6e3")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("epoca")
    ax.set_ylabel("MSE (scala logaritmica)")
    ax.set_title("Addestramento della LSTM finale", loc="left")
    ax.legend(frameon=False)
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def grafico_previsione(X, y, previsto, media_livello, std_livello, percorso):
    """T1 reale e previsto (sopra) ed errore di previsione (sotto)."""
    # La rete prevede la variazione: il livello si ottiene sommando l'ultimo noto
    ultimo = X[:, -1, 0]
    reale = (ultimo + y) * std_livello + media_livello
    stimato = (ultimo + previsto) * std_livello + media_livello
    secondi = np.arange(len(y)) + X.shape[1] - 1 + H     # istante previsto
    # Istanti in cui una pompa o la valvola cambia stato
    comandi = X[:, -1, 1:]
    cambi = np.flatnonzero((np.diff(comandi, axis=0) != 0).any(axis=1)) + 1

    fig, (sopra, sotto) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, height_ratios=[2, 1])
    sopra.plot(secondi, reale, color="#9a9a96", linewidth=4, label="reale")
    sopra.plot(secondi, stimato, color="#2a78d6", linewidth=1.5, label="previsto")
    sotto.plot(secondi, reale - stimato, color="#e34948", linewidth=1.2)
    sotto.axhline(0, color="#888888", linewidth=0.8)
    for ax in (sopra, sotto):
        for i, c in enumerate(cambi):
            ax.axvline(secondi[c], color="#888888", linewidth=0.8,
                       linestyle=":", zorder=0, label="cambio di pompa o valvola" if i == 0 else None)
        ax.grid(axis="y", color="#e6e6e3")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    sopra.set_ylabel("livello di T1\n(unità del sensore)")
    sotto.set_ylabel("reale − previsto")
    sotto.set_xlabel("secondi dall'inizio della validation")
    sopra.set_title("Tank 1 sulla validation", loc="left")
    sopra.legend(frameon=False, ncols=3, loc="lower right",
                 bbox_to_anchor=(1, 1), borderaxespad=0)
    fig.align_ylabels()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def esegui_addestramento(dati, media_livello, std_livello):
    """Addestra, salva modello, storico e grafici; restituisce il modello."""
    modello, tabella = addestra_finale(
        dati["X_train"], dati["y_train"], dati["X_valid"], dati["y_valid"])
    modello.save(FILE_MODELLO)
    tabella.to_csv(OUTPUT / "storico_lstm.csv")
    grafico_storico(tabella, OUTPUT / "storico_lstm.png")

    # Confronto con la previsione banale "il livello non cambia"
    print("\nRMSE in unita' del sensore:")
    for nome in ("train", "valid"):
        y = dati[f"y_{nome}"]
        previsto = modello.predict(dati[f"X_{nome}"], verbose=0).ravel()
        print(f"  {nome}: LSTM {rmse(y - previsto) * std_livello:.1f}, "
              f"previsione banale {rmse(y) * std_livello:.1f}")
    # previsto e y sono quelli della validation, l'ultima del ciclo
    grafico_previsione(dati["X_valid"], y, previsto, media_livello, std_livello,
                       OUTPUT / "previsione_validation.png")
    print(f"Grafici salvati in: {OUTPUT}")
    print(f"Modello salvato in: {FILE_MODELLO}")
    return modello
