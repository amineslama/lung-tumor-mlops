"""Chargement du modèle et prédiction pour un patient (utilisé par l'API)."""
import json

import joblib
import pandas as pd

from src.config import CLASSES, FEATURES, METRICS_PATH, MODEL_PATH
from src.validate_data import RULES

_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def model_version():
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return f"{m['model_type']} ({m['trained_at']})"
    return "inconnue"


def check_input(data):
    """Renvoie une liste d'erreurs (vide si les données sont correctes)."""
    if not isinstance(data, dict):
        return ["Le corps de la requête doit être un objet JSON"]
    errors = []
    for col in FEATURES:
        if col not in data:
            errors.append(f"champ manquant : {col}")
            continue
        try:
            v = float(data[col])
        except (TypeError, ValueError):
            errors.append(f"{col} doit être un nombre")
            continue
        lo, hi = RULES[col]
        if not lo <= v <= hi:
            errors.append(f"{col} doit être entre {lo} et {hi}")
    return errors


def predict_one(data):
    x = pd.DataFrame([{c: float(data[c]) for c in FEATURES}])
    proba = float(get_model().predict_proba(x)[0, 1])
    label = int(proba >= 0.5)
    return {"prediction": CLASSES[label], "probabilite_malin": round(proba, 3)}
