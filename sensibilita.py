"""
Analisi di sensibilita' sul test 1: come ridurre ritardo iniziale e coda.

Ogni esperimento cambia una sola scelta rispetto alla configurazione base:
  1. persistenza: 3 secondi invece di 6
  2. doppia soglia: allarme immediato se il residuo supera anche la soglia alta
     (massimo sulla calibrazione x 1.2)
  3. orizzonte di previsione: 5 secondi invece di 10 (rete riaddestrata)
Alla fine il metodo avanzato unisce doppia soglia e orizzonte di 5 secondi.

Le soglie vengono sempre ricalcolate sulla calibrazione, mai sul test.
Ogni configurazione passa da valutazione.py, che ne salva i grafici.

Uso (dopo main.py; serve TensorFlow):
  python sensibilita.py                 riusa le reti gia' addestrate, se ci sono
  python sensibilita.py --riaddestra    riaddestra la rete con orizzonte 5
  python sensibilita.py --output CARTELLA
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modello import FINESTRA, addestra_finale, rmse
from preprocessing import OUTPUT
from rilevatore import PERSISTENZA, calcola_errori, calibra
from scelta_finestra import H, LIVELLO, crea_finestre
from valutazione import ARANCIO, ROSSO, TOLLERANZA, valuta

H_CORTO = 5
CONFIGURAZIONI = {      # nome: (orizzonte, persistenza, doppia soglia)
    "base": (H, PERSISTENZA, False),
    "persistenza_3": (H, 3, False),
    "doppia_soglia": (H, PERSISTENZA, True),
    "orizzonte_5": (H_CORTO, PERSISTENZA, False),
    "avanzato": (H_CORTO, PERSISTENZA, True),
}


def addestra_corto(parti, std_livello, percorso):
    """Stessa rete e stessi parametri di main.py, con orizzonte H_CORTO."""
    print(f"Addestramento con orizzonte {H_CORTO} s (qualche minuto)...", flush=True)
    dati = [a for nome in ("train", "valid")
            for a in crea_finestre(parti[nome], FINESTRA, h=H_CORTO)]
    modello, tabella = addestra_finale(*dati, verbose=0)
    modello.save(percorso)
    X, y = dati[2:]
    errore = (y - modello.predict(X, verbose=0).ravel()) * std_livello
    print(f"{len(tabella)} epoche, RMSE di validation {rmse(errore):.1f} "
          f"(previsione banale {rmse(y) * std_livello:.1f})")
    return modello


def riassumi(nome, p, r, m, eventi, allarmi):
    """Una riga della tabella finale."""
    fine = eventi["fine"].iloc[-1]
    coda = int(r["allarme"].loc[fine + pd.Timedelta(seconds=1):
                                fine + pd.Timedelta(seconds=TOLLERANZA)].sum())
    return {"configurazione": nome, "soglia": p["soglia"],
            "soglia_alta": p["soglia_alta"],
            "ritardo_s": eventi["ritardo_s"].iloc[0], "coda_s": coda,
            "falsi_episodi": int((~allarmi["corretto"].astype(bool)).sum()),
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}


def grafico_confronto(allarmi, inizio, fine, percorso):
    """Una striscia per configurazione: quando l'allarme e' acceso."""
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.axvspan(0, (fine - inizio).total_seconds() + 1, color=ROSSO, alpha=0.18, lw=0,
               label="anomalia vera")
    for i, serie in enumerate(allarmi.values()):
        t = (serie.index[serie] - inizio).total_seconds()
        ax.broken_barh([(s, 1) for s in t], (i - 0.3, 0.6), color=ARANCIO, lw=0,
                       label="allarme" if i == 0 else None)
    ax.set_yticks(range(len(allarmi)), [n.replace("_", " ") for n in allarmi])
    ax.invert_yaxis()
    ax.set_xlim(-20, (fine - inizio).total_seconds() + TOLLERANZA)
    ax.set_xlabel("secondi dall'inizio dell'attacco")
    ax.set_title("Ritardo e coda dell'allarme", loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    fig.savefig(percorso, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Analisi di sensibilita' sul test 1")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati di main.py")
    parser.add_argument("--riaddestra", action="store_true",
                        help="riaddestra la rete con orizzonte corto")
    args = parser.parse_args()
    nomi = ("train", "valid", "calib")
    richiesti = [f"{n}_norm.csv" for n in nomi] + ["scaler.csv", "lstm_tank1.keras"]
    mancanti = [n for n in richiesti if not (args.output / n).exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {args.output}: {', '.join(mancanti)}. "
                         "Esegui prima main.py.")

    from tensorflow import keras       # importato qui: serve solo per le reti

    cartella = args.output / "sensibilita"
    cartella.mkdir(exist_ok=True)
    scaler = pd.read_csv(args.output / "scaler.csv", index_col=0)
    std_livello = scaler.loc[LIVELLO, "std"]
    parti = {n: pd.read_csv(args.output / f"{n}_norm.csv", index_col=0,
                            parse_dates=True) for n in nomi}

    print("=== Reti ===")
    modelli = {H: keras.models.load_model(args.output / "lstm_tank1.keras")}
    percorso = cartella / f"lstm_h{H_CORTO}.keras"
    if percorso.exists() and not args.riaddestra:
        print(f"Riuso {percorso.name} (per rifarla: --riaddestra)")
        modelli[H_CORTO] = keras.models.load_model(percorso)
    else:
        modelli[H_CORTO] = addestra_corto(parti, std_livello, percorso)
    residui = {h: calcola_errori(modello, parti["calib"], std_livello, h).abs()
               for h, modello in modelli.items()}

    righe, allarmi_tutti = [], {}
    for nome, (h, persistenza, doppia) in CONFIGURAZIONI.items():
        print(f"\n=== {nome}: orizzonte {h} s, persistenza {persistenza}, "
              f"doppia soglia {'si' if doppia else 'no'} ===")
        p = calibra(residui[h], modelli[h].input_shape[1], h, persistenza, doppia)
        dove = cartella / nome
        dove.mkdir(exist_ok=True)
        (dove / "soglia.json").write_text(json.dumps(p, indent=2), encoding="utf-8")
        r, m, eventi, allarmi = valuta(modelli[h], scaler, p, dove,
                                       f"Test 1, {nome.replace('_', ' ')}")
        plt.close("all")
        righe.append(riassumi(nome, p, r, m, eventi, allarmi))
        allarmi_tutti[nome] = r["allarme"]

    tabella = pd.DataFrame(righe)
    tabella.to_csv(cartella / "confronto.csv", index=False)
    grafico_confronto(allarmi_tutti, eventi["inizio"].iloc[0], eventi["fine"].iloc[0],
                      cartella / "confronto.png")
    print("\n=== Confronto ===")
    print(tabella.round(3).to_string(index=False, na_rep="-"))
    print(f"\nSalvati in {cartella}: confronto.csv, confronto.png e una cartella "
          "di grafici per ogni configurazione")


if __name__ == "__main__":
    main()
