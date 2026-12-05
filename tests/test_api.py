import pytest

from src.app import app

PATIENT = {"age": 68, "sexe": 1, "paquets_annee": 40, "taille_nodule_mm": 22,
           "densite_hu": 20, "spiculation": 1, "contour_irregulier": 1,
           "lobe_superieur": 1, "croissance_mm_an": 3.5, "antecedents_familiaux": 0}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_prediction_valide(client):
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.get_json()
    assert body["prediction"] in ("benin", "malin")
    assert 0 <= body["probabilite_malin"] <= 1


def test_champ_manquant_renvoie_400(client):
    r = client.post("/predict", json={"age": 60})
    assert r.status_code == 400
    assert "erreurs" in r.get_json()


def test_valeur_hors_limite_renvoie_400(client):
    r = client.post("/predict", json=PATIENT | {"taille_nodule_mm": 500})
    assert r.status_code == 400
