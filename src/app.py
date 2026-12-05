"""API Flask + petite interface web pour la classification des nodules."""
import csv
from datetime import datetime

from flask import Flask, jsonify, render_template, request

from src.config import FEATURES, LOG_PATH, ROOT
from src.predict import check_input, model_version, predict_one

app = Flask(__name__, template_folder=str(ROOT / "templates"))
app.json.ensure_ascii = False
STATS = {"total": 0, "malin": 0, "benin": 0, "erreurs": 0}


def log_prediction(data, result):
    """Journalise chaque prédiction : base du monitoring."""
    if app.config.get("TESTING"):
        return  # pas de journalisation pendant les tests
    LOG_PATH.parent.mkdir(exist_ok=True)
    new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["horodatage"] + FEATURES + ["prediction", "probabilite_malin"])
        w.writerow([datetime.now().isoformat(timespec="seconds")]
                   + [data[c] for c in FEATURES]
                   + [result["prediction"], result["probabilite_malin"]])


@app.get("/")
def home():
    return render_template("index.html", features=FEATURES)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "modele": model_version()})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    errors = check_input(data)
    if errors:
        STATS["erreurs"] += 1
        return jsonify({"erreurs": errors}), 400
    result = predict_one(data)
    STATS["total"] += 1
    STATS[result["prediction"]] += 1
    log_prediction(data, result)
    return jsonify(result | {"version_modele": model_version()})


@app.get("/metrics")
def metrics():
    return jsonify(STATS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
