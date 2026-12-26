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
from matplotlib.colors import LinearSegmentedColormap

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
ETICHETTE = {
    "base": "avanzato (base)", "senza_T1": "senza T1",
    "senza_comandi": "senza pompe e valvola", "comandi_passati": "solo comandi passati",
    "dense": "Dense al posto di LSTM", "lstm_2_layer": "2 layer LSTM",
}
SCURO, ARANCIO, ROSSO = "#243447", "#D96528", "#d62728"
MAPPA = LinearSegmentedColormap.from_list("ritardo", ["#e3eefb", "#2a78d6", "#123f75"])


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


def grafico_confronto(ritardi, conta, tabella, attacchi, titolo, percorso):
    """Tabella a colori: ritardo medio di ogni variante su ogni attacco visibile."""
    fig, ax = plt.subplots(figsize=(3.5 + 1.9 * (len(conta.columns) + 1), 5.2))
    massimo = max(20, np.nanmax(ritardi.to_numpy()))
    ax.imshow(ritardi.to_numpy(), cmap=MAPPA, vmin=0, vmax=massimo, aspect="auto")
    for i, nome in enumerate(conta.index):
        for j, n in enumerate(conta.columns):
            reti, s = conta.loc[nome, n], ritardi.loc[nome, n]
            if reti == 0:
                ax.text(j, i, "non rilevato", ha="center", va="center", color=ROSSO)
                continue
            testo = f"{s:.0f} s" + ("" if reti == len(SEMI)
                                    else f"\n({reti} su {len(SEMI)} reti)")
            ax.text(j, i, testo, ha="center", va="center", fontsize=12,
                    color="white" if s > 0.42 * massimo else SCURO)
        falsi = tabella.loc[nome, "falsi_episodi"]
        ax.text(len(conta.columns), i, f"{falsi:.1f}".replace(".0", "").replace(".", ","), ha="center",
                va="center", fontsize=12, color=SCURO)
    colonne = [f"{n}\n" + attacchi.loc[n, "attacco"].replace(" (", "\n(")
               for n in conta.columns] + ["falsi allarmi\n(media)"]
    ax.set_xlim(-0.5, len(colonne) - 0.5)
    ax.set_xticks(range(len(colonne)), colonne)
    ax.set_yticks(range(len(conta)), [ETICHETTE[n] for n in conta.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(0.5, len(colonne) - 1), minor=True)
    ax.set_yticks(np.arange(0.5, len(conta) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"{titolo}: dopo quanti secondi scatta l'allarme", loc="left", pad=14)
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def grafico_residui(residui, allarmi, soglie, attacchi, titolo, percorso):
    """
    Una riga per variante (primo seme): residuo diviso per la soglia della rete.
    Cosi' le varianti si confrontano sulla stessa scala: sopra 1 e' oltre la soglia.
    """
    from valutazione import episodi

    seme, tetto = SEMI[0], 5
    fig, assi = plt.subplots(len(VARIANTI), 1, figsize=(13, 11), sharex=True)
    for ax, nome in zip(assi, VARIANTI):
        r, allarme, p = residui[nome, seme], allarmi[nome, seme], soglie[nome, seme]
        minuti = (r.index - r.index[0]).total_seconds() / 60
        relativo = r / p["soglia"]
        for n, a in attacchi.iterrows():
            x = [(t - r.index[0]).total_seconds() / 60 for t in (a["inizio"], a["fine"])]
            colore = ROSSO if a["visibile_T1"] else "#9a9a96"
            ax.axvspan(*x, color=colore, alpha=0.15, lw=0)
            if a["visibile_T1"] and ax is assi[0]:
                ax.text(x[0], 1.04, f"attacco {n}", fontsize=9, color=SCURO,
                        transform=ax.get_xaxis_transform())
        # Almeno 3 secondi di larghezza, per vedere anche gli allarmi di 1 secondo
        barre = [((a - r.index[0]).total_seconds() / 60,
                  max(3, (b - a).total_seconds() + 1) / 60) for a, b in episodi(allarme)]
        ax.broken_barh(barre, (0, tetto), color=ARANCIO, alpha=0.45, lw=0,
                       label="allarme acceso")
        ax.plot(minuti, relativo.clip(upper=tetto), color=SCURO, lw=1, label="residuo")
        ax.axhline(1, color=ARANCIO, ls="--", lw=1.2, label="soglia")
        ax.axhline(p["soglia_alta"] / p["soglia"], color=ROSSO, ls=":", lw=1.2,
                   label="soglia alta")
        ax.set_ylim(0, tetto)
        ax.set_yticks([0, 1, 3, 5], ["0", "1", "3", "5+"])
        ax.set_title(f"{ETICHETTE[nome]}  (soglia {p['soglia']:.0f})", loc="left",
                     fontsize=10, pad=14 if ax is assi[0] else 4)
        ax.set_xlim(0, minuti[-1] + 0.05)
        ax.spines[["top", "right"]].set_visible(False)
    assi[0].legend(loc="lower right", bbox_to_anchor=(1, 1.12), ncols=4, frameon=False)
    assi[-1].set_xlabel(f"minuti dalle {r.index[0]:%H:%M:%S}   (rosso = attacco visibile "
                        "su T1, grigio = altri attacchi)")
    fig.suptitle(f"{titolo}: residuo in multipli della soglia (seme {seme})", x=0.01,
                 ha="left")
    fig.tight_layout()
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
    righe, per_attacco, residui, allarmi, soglie = [], [], {}, {}, {}
    for nome, file in reti.items():
        print(f"  {nome}...", flush=True)
        for p in json.loads(file.read_text(encoding="utf-8")):
            rete = keras.models.load_model(file.parent / p["file"])
            residuo = calcola_residuo(rete, Z, VARIANTI[nome][0],
                                      scaler.loc[LIVELLO, "std"])
            allarme = calcola_allarme(residuo, p["soglia"], p["persistenza"],
                                      p["soglia_alta"])
            ritardi, m = misura(attacchi, allarme)
            chiave = (nome, p["seme"])
            residui[chiave], allarmi[chiave], soglie[chiave] = residuo, allarme, p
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
    medi = per_attacco.pivot_table(index="variante", columns="attacco",
                                   values="ritardo_s", aggfunc="mean")
    medi = medi.reindex(index=list(VARIANTI), columns=visibili)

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
    titolo = f"Test {test}"
    grafico_confronto(medi, conta, tabella, attacchi, titolo,
                      cartella / f"{base}_confronto.png")
    grafico_residui(residui, allarmi, soglie, attacchi, titolo,
                    cartella / f"{base}_residui.png")
    print(f"\nSalvati in {cartella}: {base}_confronto.csv e .png, {base}_semi.csv, "
          f"{base}_attacchi.csv, {base}_residui.png")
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
