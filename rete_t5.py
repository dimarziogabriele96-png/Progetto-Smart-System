"""
Ablation, componente 1: LSTM sul tank 5.

Stesso metodo della proposta sul tank 1 (finestra 30 s, orizzonte 5 s, doppia
soglia), con altre colonne: livello di T5, pompa 4 (riempie) e valvola 20 (svuota).
Serve per i guasti che T1 non mostra, come quello della valvola 20.

Si addestra con 3 semi. I pesi usati nell'ensemble sono quelli con l'errore di
validation piu' basso: i file di attacco non servono e non vengono letti qui.

Uso (dopo main.py; serve TensorFlow):
  python rete_t5.py
  python rete_t5.py --output CARTELLA
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from modello import FINESTRA, addestra_finale, rmse
from preprocessing import OUTPUT
from rilevatore import PERSISTENZA, calcola_errori, calibra
from scelta_finestra import crea_finestre

COLONNE = {"livello": "Tank_5", "attuatori": ["Pump_4", "Valv_20"]}
ORIZZONTE = 5
SEMI = (0, 1, 2)


def esegui_rete_t5(output):
    """Addestra le reti, sceglie i pesi e salva tutto in output/ensemble."""
    nomi = ("train", "valid", "calib")
    mancanti = [f for f in [f"{n}_norm.csv" for n in nomi] + ["scaler.csv"]
                if not (output / f).exists()]
    if mancanti:
        raise SystemExit(f"Mancano in {output}: {', '.join(mancanti)}. "
                         "Esegui prima main.py.")
    cartella = output / "ensemble"
    cartella.mkdir(exist_ok=True)
    std = pd.read_csv(output / "scaler.csv", index_col=0).loc["Tank_5", "std"]
    parti = {n: pd.read_csv(output / f"{n}_norm.csv", index_col=0, parse_dates=True)
             for n in nomi}
    dati = [a for n in ("train", "valid")
            for a in crea_finestre(parti[n], FINESTRA, h=ORIZZONTE, **COLONNE)]
    X, y = dati[2:]
    print(f"Previsione banale sulla validation: RMSE {rmse(y) * std:.1f}")

    reti = []
    for seme in SEMI:
        modello, tabella = addestra_finale(*dati, verbose=0, seme=seme)
        errore = (y - modello.predict(X, verbose=0).ravel()) * std
        residuo = calcola_errori(modello, parti["calib"], std, ORIZZONTE,
                                 **COLONNE).abs()
        p = calibra(residuo, FINESTRA, ORIZZONTE, PERSISTENZA, doppia_soglia=True)
        p.update(seme=seme, rmse_validation=rmse(errore), file=f"t5_seme{seme}.keras")
        modello.save(cartella / p["file"])
        reti.append(p)
        print(f"seme {seme}: {len(tabella)} epoche, RMSE {p['rmse_validation']:.1f}, "
              f"soglia {p['soglia']:.1f}, soglia alta {p['soglia_alta']:.1f}", flush=True)

    scelta = min(reti, key=lambda p: p["rmse_validation"])
    (cartella / "t5.json").write_text(
        json.dumps({"scelto": scelta["seme"], "reti": reti}, indent=2), encoding="utf-8")
    print(f"Pesi scelti: seme {scelta['seme']} (validation piu' bassa). "
          f"Salvati in {cartella}")


def main():
    parser = argparse.ArgumentParser(description="LSTM sul tank 5")
    parser.add_argument("--output", type=Path, default=OUTPUT, metavar="CARTELLA",
                        help="cartella con i risultati di main.py")
    esegui_rete_t5(parser.parse_args().output)


if __name__ == "__main__":
    main()
