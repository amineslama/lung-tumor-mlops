"""Valide les données AVANT l'entraînement (étape MLOps « data validation »)."""
import json
import sys

import pandas as pd

from src.config import FEATURES, ROOT, TARGET, load_params

RULES = {  # colonne : (minimum, maximum)
    "age": (18, 100), "sexe": (0, 1), "paquets_annee": (0, 150),
    "taille_nodule_mm": (1, 100), "densite_hu": (-1000, 400),
    "spiculation": (0, 1), "contour_irregulier": (0, 1),
    "lobe_superieur": (0, 1), "croissance_mm_an": (0, 30),
    "antecedents_familiaux": (0, 1), TARGET: (0, 1),
}


def validate(df):
    errors = []
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        return [f"Colonnes manquantes : {missing}"]
    if df.isnull().sum().sum() > 0:
        errors.append(f"Valeurs manquantes : {int(df.isnull().sum().sum())}")
    for col, (lo, hi) in RULES.items():
        bad = ((df[col] < lo) | (df[col] > hi)).sum()
        if bad:
            errors.append(f"{col} : {bad} valeur(s) hors de [{lo}, {hi}]")
    if df[TARGET].nunique() < 2:
        errors.append("La cible ne contient qu'une seule classe")
    if len(df) < 200:
        errors.append(f"Trop peu de lignes : {len(df)}")
    return errors


if __name__ == "__main__":
    params = load_params()
    df = pd.read_csv(ROOT / params["data"]["path"])
    print(f"Fichier : {params['data']['path']} ({len(df)} lignes, {df.shape[1]} colonnes)")
    errors = validate(df)
    if errors:
        print("VALIDATION ÉCHOUÉE :")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    counts = df[TARGET].value_counts().sort_index()
    print(f"Bénins : {counts[0]} | Malins : {counts[1]}")
    report = {"lignes": len(df), "benins": int(counts[0]), "malins": int(counts[1]), "statut": "OK"}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("VALIDATION OK : les données peuvent être utilisées.")
