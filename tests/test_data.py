import pandas as pd

from src.config import FEATURES, ROOT, TARGET, load_params
from src.validate_data import validate


def load():
    return pd.read_csv(ROOT / load_params()["data"]["path"])


def test_colonnes_presentes():
    df = load()
    for col in FEATURES + [TARGET]:
        assert col in df.columns


def test_donnees_valides():
    assert validate(load()) == []


def test_validation_detecte_une_erreur():
    df = load()
    df.loc[0, "age"] = 250          # âge impossible
    assert any("age" in e for e in validate(df))
