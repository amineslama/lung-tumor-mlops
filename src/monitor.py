"""Surveillance : compare un lot de données de production aux données d'entraînement.

Une colonne est en dérive si sa moyenne s'est déplacée de plus de 0,5 écart-type.
Usage : python -m src.monitor data/new/production_batch.csv
"""
import sys

import pandas as pd

from src.config import FEATURES, ROOT, load_params

THRESHOLD = 0.5

if __name__ == "__main__":
    ref = pd.read_csv(ROOT / load_params()["data"]["path"])
    new = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "logs" / "predictions.csv")
    print(f"Référence : {len(ref)} lignes | Production : {len(new)} lignes")
    print(f"{'variable':<24}{'moy. ref':>10}{'moy. prod':>11}{'écart (σ)':>11}  statut")
    drift = []
    for col in FEATURES:
        shift = abs(new[col].mean() - ref[col].mean()) / (ref[col].std() or 1)
        status = "DÉRIVE" if shift > THRESHOLD else "ok"
        if status == "DÉRIVE":
            drift.append(col)
        print(f"{col:<24}{ref[col].mean():>10.2f}{new[col].mean():>11.2f}{shift:>11.2f}  {status}")
    if drift:
        print(f"ALERTE : dérive détectée sur {', '.join(drift)} -> réentraîner le modèle.")
        sys.exit(1)
    print("Aucune dérive détectée.")
