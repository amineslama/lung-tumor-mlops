# lung-tumor-mlops

Projet pédagogique MLOps : classification de nodules pulmonaires (bénin / malin)
avec pipeline **DVC**, validation des données, API Flask, tests, Docker et CI/CD GitHub Actions.

> ⚠️ Données **synthétiques** générées par `src/generate_data.py`.
> Ce projet sert à apprendre le MLOps : il ne doit jamais être utilisé pour un diagnostic médical.

## Démarrage rapide (Ubuntu / WSL)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
dvc repro                # génère les données, les valide, entraîne le modèle
pytest
python -m src.app        # puis ouvrir http://localhost:5000
```

Tester l'API (2e terminal) :
```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d @examples/patient_malin.json
```

## DVC
| Commande | Rôle |
|---|---|
| `dvc repro` | Rejoue le pipeline (seulement les étapes modifiées) |
| `dvc dag` | Affiche le graphe du pipeline |
| `dvc params diff` / `dvc metrics diff` | Compare paramètres / métriques avec le dernier commit |
| `dvc push` / `dvc pull` | Envoie / récupère données et modèles vers / depuis le stockage DVC |
| `dvc checkout` | Remet les données et le modèle de la version Git courante |

## Docker
```bash
dvc repro
docker build -t lung-tumor-api:1.0 .
docker run -d -p 5000:5000 --name lung lung-tumor-api:1.0
```

## Structure
| Dossier / fichier | Rôle |
|---|---|
| `dvc.yaml` | Pipeline : generate → validate → train |
| `params.yaml` | Paramètres des données, du modèle et seuils de qualité |
| `src/` | Code : génération, validation, entraînement, API, monitoring |
| `tests/` | Tests automatisés (pytest) |
| `examples/` | Patients fictifs pour tester l'API |
| `.github/workflows/` | CI (pipeline + tests) et CD (publication de l'image) |
