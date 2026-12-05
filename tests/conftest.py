"""Prépare les tests : données et modèle doivent exister (normalement via « dvc repro »)."""
import joblib
import pytest

from src.config import MODEL_PATH, ROOT, load_params
from src.generate_data import generate
from src.train import train


@pytest.fixture(scope="session", autouse=True)
def donnees_et_modele():
    params = load_params()
    data_path = ROOT / params["data"]["path"]
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate(n=params["data"]["n_samples"]).to_csv(data_path, index=False)
    if not MODEL_PATH.exists():
        model, _ = train(params)
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
