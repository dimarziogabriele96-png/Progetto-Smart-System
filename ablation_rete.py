"""
Ablation della rete: cosa succede se si toglie o si cambia un pezzo del metodo
avanzato (LSTM su T1, orizzonte 5 s, doppia soglia).

  base             rete del metodo avanzato: T1, pompa 2, pompa 4, valvola 18
  senza_T1         in ingresso solo i comandi
  senza_comandi    in ingresso solo il livello di T1
  comandi_passati  i comandi si fermano all'istante in cui si prevede, invece di
                   arrivare all'istante previsto
  dense            rete Dense al posto della LSTM (nessuna memoria)
  lstm_2_layer     due LSTM una dopo l'altra

Ogni variante cambia una sola cosa e si addestra con 3 semi. Finestra, orizzonte,
persistenza e regola delle soglie sono quelli del metodo avanzato; il valore delle
soglie si ricalcola sulla calibrazione. I file di attacco non servono per addestrare.

La rete prevede la variazione del livello, che si somma all'ultimo valore misurato:
in senza_T1 il livello sparisce dall'ingresso, ma resta il punto di partenza.

Uso (dopo main.py; serve TensorFlow):
  python ablation_rete.py                          addestra le reti che mancano
  python ablation_rete.py --varianti dense base    solo alcune varianti
  python ablation_rete.py --riaddestra             rifa' tutto (es. dopo main.py)
Poi il confronto sui test:
  python valutazione.py --test 3 --metodo ablation_rete
  python valutazione.py --test 4 --metodo ablation_rete
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modello import (BATCH, EPOCHE_MAX, FATTORE_LR, FINESTRA, LEARNING_RATE,
                     LR_MINIMO, PAZIENZA_LR, PAZIENZA_STOP, UNITA, rmse)
from preprocessing import CARTELLA, OUTPUT, carica, normalizza
from rilevatore import PERSISTENZA, calcola_allarme, calibra
from scelta_finestra import ATTUATORI, LIVELLO, crea_finestre

ORIZZONTE = 5
SEMI = (0, 1, 2)
VARIANTI = {            # nome: (ingresso, struttura)
    "base": ("tutto", "lstm"),
    "senza_T1": ("comandi", "lstm"),
    "senza_comandi": ("livello", "lstm"),
    "comandi_passati": ("passati", "lstm"),
    "dense": ("tutto", "dense"),
    "lstm_2_layer": ("tutto", "lstm_2"),
}
BLU, SCURO, ROSSO = "#2a78d6", "#243447", "#d62728"


def finestre(df, ingresso):
    """Finestre di crea_finestre, con le sole variabili previste dalla variante."""
    if ingresso == "passati":
        # crea_finestre sposta i comandi avanti di ORIZZONTE: qui si annulla
        df = df.copy()
        df[ATTUATORI] = df[ATTUATORI].shift(ORIZZONTE).bfill()
    X, y = crea_finestre(df, FINESTRA, h=ORIZZONTE)
    if ingresso == "comandi":
        X = X[:, :, 1:]
    elif ingresso == "livello":
        X = X[:, :, :1]
    return X, y


def crea_rete(struttura, forma):
    from tensorflow import keras       # importato qui: serve solo per addestrare

    strati = {
        "lstm": lambda: [keras.layers.LSTM(UNITA)],
        "lstm_2": lambda: [keras.layers.LSTM(UNITA, return_sequences=True),
                           keras.layers.LSTM(UNITA)],
        "dense": lambda: [keras.layers.Flatten(),
                          keras.layers.Dense(UNITA, activation="relu")],
    }[struttura]()
    rete = keras.Sequential([keras.layers.Input(shape=forma), *strati,
                             keras.layers.Dense(1)])
    rete.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                 loss="mse")
    return rete


def addestra(struttura, X_train, y_train, X_valid, y_valid, seme):
    """Stesse regole di modello.addestra_finale, con la struttura della variante."""
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seme)
    rete = crea_rete(struttura, X_train.shape[1:])
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=FATTORE_LR, patience=PAZIENZA_LR,
            min_delta=0, min_lr=LR_MINIMO),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PAZIENZA_STOP, restore_best_weights=True),
    ]
    storico = rete.fit(
        X_train, y_train, validation_data=(X_valid, y_valid), epochs=EPOCHE_MAX,
        batch_size=BATCH, callbacks=callbacks, verbose=0)
    return rete, len(storico.history["loss"])


def calcola_residuo(rete, df, ingresso, std_livello):
    X, y = finestre(df, ingresso)
    errore = (y - rete.predict(X, verbose=0).ravel()) * std_livello
    return pd.Series(np.abs(errore), index=df.index[FINESTRA - 1 + ORIZZONTE:],
                     name="residuo")


def addestra_variante(nome, parti, std_livello, cartella):
    """Addestra la variante con ogni seme e salva reti e soglie."""
    ingresso, struttura = VARIANTI[nome]
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / "reti.json").unlink(missing_ok=True)    # valido solo a fine lavoro
    dati = [a for n in ("train", "valid") for a in finestre(parti[n], ingresso)]
    X, y = dati[2:]
    reti = []
    for seme in SEMI:
        rete, epoche = addestra(struttura, *dati, seme)
        errore = (y - rete.predict(X, verbose=0).ravel()) * std_livello
        residuo = calcola_residuo(rete, parti["calib"], ingresso, std_livello)
        p = calibra(residuo, FINESTRA, ORIZZONTE, PERSISTENZA, doppia_soglia=True)
        p.update(seme=seme, file=f"seme{seme}.keras", epoche=epoche,
                 parametri=rete.count_params(), rmse_validation=rmse(errore))
        rete.save(cartella / p["file"])
        reti.append(p)
        print(f"  {nome}, seme {seme}: {epoche} epoche, RMSE "
              f"{p['rmse_validation']:.1f}, soglia {p['soglia']:.1f}, "
              f"soglia alta {p['soglia_alta']:.1f}", flush=True)
    (cartella / "reti.json").write_text(json.dumps(reti, indent=2), encoding="utf-8")


# --- Confronto sui test, chiamato da valutazione.py --------------------------

def misura(attacchi, allarme):
    """Attacchi visibili su T1 rilevati, ritardi e allarmi fuori da quegli attacchi."""
    from valutazione import TOLLERANZA, associa, episodi

    esiti, _ = associa(attacchi, allarme)
    visibili = esiti[esiti["visibile_T1"]]
    ritardi = visibili.loc[visibili["esito"] == "allarme", "ritardo_s"]
    fuori = allarme.copy()
    for a in visibili.itertuples():
        fuori.loc[a.inizio:a.fine + pd.Timedelta(seconds=TOLLERANZA)] = False
    return ritardi, {"rilevati": len(ritardi), "visibili": len(visibili),
                     "ritardo_mediano_s": ritardi.median(),
                     "falsi_episodi": len(episodi(fuori, TOLLERANZA)),
                     "falsi_secondi": int(fuori.sum())}


def grafico_misure(semi, titolo, percorso):
    """Un punto per seme e una linea sulla media, per ogni misura."""
    misure = {"rilevati": "attacchi visibili rilevati",
              "ritardo_mediano_s": "ritardo mediano (s)",
              "falsi_episodi": "falsi allarmi (episodi)",
              "falsi_secondi": "falsi allarmi (secondi)"}
    nomi = list(VARIANTI)
    fig, assi = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, (colonna, testo) in zip(assi, misure.items()):
        for i, nome in enumerate(nomi):
            v = semi.loc[semi["variante"] == nome, colonna].dropna()
            if v.empty:
                continue
            ax.plot(v, i + np.linspace(-0.18, 0.18, len(v)), "o", ms=8, color=BLU,
                    mec="white", label="un seme" if i == 0 else None)
            ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color=SCURO, lw=2,
                    label="media" if i == 0 else None)
        ax.set_title(testo, loc="left", fontsize=11)
        ax.set_xlim(left=0, right=max(1, semi[colonna].max()) * 1.1)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    assi[0].set_yticks(range(len(nomi)), [n.replace("_", " ") for n in nomi])
    assi[0].invert_yaxis()
    fig.suptitle(titolo, x=0.01, ha="left")
    fig.legend(*assi[0].get_legend_handles_labels(), loc="upper right", ncols=2,
               frameon=False)
    fig.tight_layout()
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def grafico_allarmi(allarmi, attacchi, titolo, percorso):
    """Una riga per variante e seme: quando l'allarme e' acceso."""
    from valutazione import episodi

    inizio = next(iter(allarmi.values())).index[0]
    minuti = lambda t: (t - inizio).total_seconds() / 60
    fig, ax = plt.subplots(figsize=(13, 6))
    for n, a in attacchi.iterrows():
        colore = ROSSO if a["visibile_T1"] else "#9a9a96"
        ax.axvspan(minuti(a["inizio"]), minuti(a["fine"]), color=colore, alpha=0.2, lw=0)
        ax.axvline(minuti(a["inizio"]), color=colore, lw=0.8, alpha=0.7)
        ax.text(minuti(a["inizio"]), 1.01, f"{n}", color=SCURO, fontsize=9,
                transform=ax.get_xaxis_transform())
    for (nome, seme), serie in allarmi.items():
        y = list(VARIANTI).index(nome) + (seme - 1) * 0.27
        ax.broken_barh([(minuti(a), minuti(b) - minuti(a) + 1 / 60)
                        for a, b in episodi(serie)], (y - 0.11, 0.22), color=BLU)
    ax.set_yticks(range(len(VARIANTI)), [n.replace("_", " ") for n in VARIANTI])
    ax.set_ylim(len(VARIANTI) - 0.5, -0.5)
    ax.set_xlim(0, minuti(serie.index[-1]) + 1 / 60)
    ax.set_xlabel(f"minuti dalle {inizio:%H:%M:%S}   (tre righe per variante: una per "
                  "seme; rosso = attacco visibile su T1, grigio = altri attacchi)")
    ax.set_title(titolo, loc="left", pad=20)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def valuta_ablation(output, cartella, test, titolo):
    """Applica tutte le varianti al test e le confronta. Non addestra nulla."""
    from valutazione import elenco_attacchi

    reti = {n: output / "ablation_rete" / n / "reti.json" for n in VARIANTI}
    mancanti = [n for n, f in reti.items() if not f.exists()]
    if mancanti:
        raise SystemExit(f"Mancano le reti di: {', '.join(mancanti)}. "
                         "Esegui prima ablation_rete.py.")
    from tensorflow import keras       # importato qui: serve solo per prevedere

    scaler = pd.read_csv(output / "scaler.csv", index_col=0)
    Z = normalizza(carica(CARTELLA / f"phy_att_{test}.csv"), scaler["media"],
                   scaler["std"])
    attacchi = elenco_attacchi(test)
    righe, per_attacco, allarmi = [], [], {}
    for nome, file in reti.items():
        print(f"  {nome}...", flush=True)
        for p in json.loads(file.read_text(encoding="utf-8")):
            rete = keras.models.load_model(file.parent / p["file"])
            residuo = calcola_residuo(rete, Z, VARIANTI[nome][0],
                                      scaler.loc[LIVELLO, "std"])
            allarme = calcola_allarme(residuo, p["soglia"], p["persistenza"],
                                      p["soglia_alta"])
            ritardi, m = misura(attacchi, allarme)
            allarmi[nome, p["seme"]] = allarme
            righe.append({"variante": nome, "seme": p["seme"],
                          "parametri": p["parametri"], "rmse_valid": p["rmse_validation"],
                          "soglia": p["soglia"], "soglia_alta": p["soglia_alta"], **m})
            per_attacco += [{"variante": nome, "attacco": n, "ritardo_s": s}
                            for n, s in ritardi.items()]
    semi = pd.DataFrame(righe)
    tabella = semi.drop(columns="seme").groupby("variante", sort=False).mean()
    visibili = attacchi.index[attacchi["visibile_T1"]]
    per_attacco = pd.DataFrame(per_attacco, columns=["variante", "attacco", "ritardo_s"])
    conta = per_attacco.groupby(["variante", "attacco"]).size().unstack(fill_value=0)
    conta = conta.reindex(index=list(VARIANTI), columns=visibili, fill_value=0)

    print(f"\nMedia di {len(SEMI)} semi (falsi = allarmi fuori dagli attacchi visibili "
          "su T1)")
    print(tabella.round(1).to_string(na_rep="-"))
    print("\nSingoli semi")
    print(semi.drop(columns=["parametri", "visibili"]).round(1)
          .to_string(index=False, na_rep="-"))
    print(f"\nQuante reti su {len(SEMI)} rilevano ogni attacco visibile su T1")
    print(conta.to_string())
    for n in visibili:
        print(f"  {n}: {attacchi.loc[n, 'attacco']}")

    base = f"test{test}"
    tabella.to_csv(cartella / f"{base}_confronto.csv")
    semi.to_csv(cartella / f"{base}_semi.csv", index=False)
    conta.to_csv(cartella / f"{base}_attacchi.csv")
    grafico_misure(semi, titolo, cartella / f"{base}_confronto.png")
    grafico_allarmi(allarmi, attacchi, titolo, cartella / f"{base}_allarmi.png")
    print(f"\nSalvati in {cartella}: {base}_confronto.csv e .png, {base}_semi.csv, "
          f"{base}_attacchi.csv, {base}_allarmi.png")
    return tabella, semi


def main():
    parser = argparse.ArgumentParser(description="Ablation della rete su T1")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati di main.py")
    parser.add_argument("--varianti", nargs="+", choices=list(VARIANTI),
                        default=list(VARIANTI), help="predefinite: tutte")
    parser.add_argument("--riaddestra", action="store_true",
                        help="rifa' anche le reti gia' presenti")
    args = parser.parse_args()
    nomi = ("train", "valid", "calib")
    mancanti = [f for f in [f"{n}_norm.csv" for n in nomi] + ["scaler.csv"]
                if not (args.output / f).exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {args.output}: {', '.join(mancanti)}. "
                         "Esegui prima main.py.")
    std = pd.read_csv(args.output / "scaler.csv", index_col=0).loc[LIVELLO, "std"]
    parti = {n: pd.read_csv(args.output / f"{n}_norm.csv", index_col=0,
                            parse_dates=True) for n in nomi}
    for nome in args.varianti:
        cartella = args.output / "ablation_rete" / nome
        if (cartella / "reti.json").exists() and not args.riaddestra:
            print(f"=== {nome}: reti gia' presenti (per rifarle: --riaddestra) ===")
            continue
        print(f"=== {nome} ===", flush=True)
        addestra_variante(nome, parti, std, cartella)
    print(f"\nReti in {args.output / 'ablation_rete'}. Per il confronto: "
          "python valutazione.py --test 3 --metodo ablation_rete (oppure --test 4)")


if __name__ == "__main__":
    main()
