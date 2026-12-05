"""Entraîne le modèle, calcule les métriques et applique la porte de qualité."""
import json
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, METRICS_PATH, MODEL_PATH, ROOT, TARGET, load_params


def build_model(cfg, seed):
    if cfg["type"] == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        clf = RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            class_weight="balanced", random_state=seed)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def train(params):
    d = params["data"]
    df = pd.read_csv(ROOT / d["path"])
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y)

    model = build_model(params["model"], d["random_state"])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        **dict(zip(["vn", "fp", "fn", "vp"], map(int, confusion_matrix(y_test, y_pred).ravel()))),
        "model_type": params["model"]["type"],
        "n_train": len(X_train), "n_test": len(X_test),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return model, metrics


if __name__ == "__main__":
    params = load_params()
    model, m = train(params)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Modèle : {params['model']['type']}  |  train={m['n_train']}  test={m['n_test']}")
    print(f"Accuracy  : {m['accuracy']:.3f}")
    print(f"Precision : {m['precision']:.3f}")
    print(f"Recall    : {m['recall']:.3f}   <- tumeurs malignes bien détectées")
    print(f"F1-score  : {m['f1']:.3f}")
    print(f"ROC AUC   : {m['roc_auc']:.3f}")
    print(f"Matrice de confusion : VN={m['vn']} FP={m['fp']} | FN={m['fn']} VP={m['vp']}")
    print(f"Modèle sauvegardé : models/model.joblib")
    print(f"Métriques sauvegardées : reports/metrics.json")

    gate = params["quality_gate"]
    if m["recall"] < gate["min_recall"] or m["accuracy"] < gate["min_accuracy"]:
        print(f"PORTE DE QUALITÉ ÉCHOUÉE : recall >= {gate['min_recall']} "
              f"et accuracy >= {gate['min_accuracy']} exigés.")
        sys.exit(1)
    print("PORTE DE QUALITÉ OK : le modèle peut être déployé.")
