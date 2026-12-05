"""Lecture centralisée de params.yaml et des chemins du projet."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
LOG_PATH = ROOT / "logs" / "predictions.csv"

FEATURES = [
    "age", "sexe", "paquets_annee", "taille_nodule_mm", "densite_hu",
    "spiculation", "contour_irregulier", "lobe_superieur",
    "croissance_mm_an", "antecedents_familiaux",
]
TARGET = "diagnostic"
CLASSES = {0: "benin", 1: "malin"}


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
