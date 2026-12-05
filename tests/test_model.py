from src.config import load_params
from src.train import train


def test_modele_respecte_la_porte_de_qualite():
    params = load_params()
    _, m = train(params)
    assert m["recall"] >= params["quality_gate"]["min_recall"]
    assert m["accuracy"] >= params["quality_gate"]["min_accuracy"]


def test_metriques_entre_0_et_1():
    _, m = train(load_params())
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0 <= m[k] <= 1
