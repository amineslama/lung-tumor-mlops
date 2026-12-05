"""Génère un jeu de données SYNTHÉTIQUE de nodules pulmonaires.

ATTENTION : données fictives créées pour l'apprentissage du MLOps.
Elles ne doivent jamais servir à un diagnostic médical réel.

Usage :
    python -m src.generate_data                 # jeu d'entraînement (selon params.yaml)
    python -m src.generate_data --drift         # lot "production" avec dérive
"""
import argparse

import numpy as np
import pandas as pd

from src.config import ROOT, load_params


def generate(n=1000, seed=42, drift=False):
    rng = np.random.default_rng(seed)
    age = rng.normal(63, 10, n).clip(35, 90).round()
    sexe = rng.integers(0, 2, n)                       # 0 = femme, 1 = homme
    fumeur = rng.random(n) < (0.75 if drift else 0.55)
    paquets = np.where(fumeur, rng.gamma(3, 10, n), 0).clip(0, 100).round(1)
    taille = rng.lognormal(2.3 + (0.35 if drift else 0), 0.5, n).clip(3, 60).round(1)
    densite = rng.normal(-250, 250, n).clip(-900, 150).round()
    spic = (rng.random(n) < 0.25).astype(int)
    contour = (rng.random(n) < 0.30).astype(int)
    lobe_sup = (rng.random(n) < 0.55).astype(int)
    croissance = rng.exponential(1.2, n).clip(0, 12).round(2)
    antecedents = (rng.random(n) < 0.15).astype(int)

    # Score de risque "caché" (logistique) + bruit : plus le score est élevé,
    # plus la probabilité de malignité est forte.
    z = (-9.5 + 0.06 * (age - 60) + 0.045 * paquets + 0.38 * taille
         + 0.003 * (densite + 250) + 2.6 * spic + 1.5 * contour
         + 0.6 * lobe_sup + 1.1 * croissance + 0.9 * antecedents)
    p = 1 / (1 + np.exp(-z))
    diagnostic = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "age": age.astype(int), "sexe": sexe, "paquets_annee": paquets,
        "taille_nodule_mm": taille, "densite_hu": densite.astype(int),
        "spiculation": spic, "contour_irregulier": contour,
        "lobe_superieur": lobe_sup, "croissance_mm_an": croissance,
        "antecedents_familiaux": antecedents, "diagnostic": diagnostic,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true", help="générer un lot de production avec dérive")
    args = parser.parse_args()
    if args.drift:
        df = generate(n=300, seed=7, drift=True)
        out = ROOT / "data" / "new" / "production_batch.csv"
    else:
        d = load_params()["data"]
        df = generate(n=d["n_samples"])
        if d["include_production"]:          # réentraînement : on ajoute le lot de production
            df = pd.concat([df, generate(n=300, seed=7, drift=True)], ignore_index=True)
        out = ROOT / d["path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} lignes écrites dans {out.relative_to(ROOT)}")
    print(f"Part de tumeurs malignes : {df['diagnostic'].mean():.1%}")
