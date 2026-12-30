# Heart Disease Prediction — Projet MLOps

Projet réalisé en binôme par **Fatma et Eya** — École Polytechnique de Sousse, module MLOps 2026–2027.

## 1. Problème et objectif

Le projet étudie une tâche de **classification binaire** : prédire la classe `target` du dataset Heart Disease (`1` : présence de maladie cardiaque dans le jeu de données, `0` : absence). Il s'agit d'un projet pédagogique : les prédictions ne constituent jamais un diagnostic médical.

## 2. Données

- Fichier : `data/raw/heart.csv`
- 1 025 lignes à l'origine, 13 variables explicatives et une cible `target`.
- Les scripts éliminent les doublons exacts avant la séparation train/test. Sur la version fournie, cette opération réduit le dataset à 302 lignes.
- La séparation est stratifiée, avec 20 % pour le test et `random_state=42`.
- Les variables explicatives sont conservées dans l'ordre déclaré dans `training/train_mlflow.py`. Les valeurs manquantes éventuelles sont imputées par la médiane dans le pipeline.

Variables : `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.

## 3. Modèles et évaluation

Deux pipelines sont comparés sur le même découpage :
1. Logistic Regression avec standardisation et pondération des classes.
2. Random Forest avec imputation, pondération des classes et 300 arbres.

Métriques journalisées dans MLflow : Accuracy, Precision, Recall, F1-score et ROC-AUC. Le F1-score est le critère principal de sélection du champion ; le Recall est aussi examiné, car les faux négatifs sont importants dans un cas d'usage de dépistage. Les métriques doivent être interprétées avec prudence : le dataset est petit et la suppression des doublons réduit fortement le nombre d'observations.

## 4. Lancer l'entraînement et MLflow

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
# Linux/macOS : source .venv/bin/activate
pip install -r requirements-dev.txt
python -m training.train_mlflow
python -m training.lire_runs
```

Le script :
- prépare et sépare les données ;
- entraîne les deux modèles ;
- enregistre paramètres, métriques et modèles dans MLflow ;
- enregistre les versions dans le Model Registry ;
- affecte l'alias `champion` au modèle ayant le meilleur F1-score (Recall utilisé pour départager) ;
- exporte le champion vers `api/model/model.joblib`.

Pour utiliser l'autologging (démonstration TP3) :

```bash
python -m training.train_autolog
```

Par défaut, le tracking local utilise `sqlite:///mlflow.db`. Pour viser un serveur distant, définir `MLFLOW_TRACKING_URI`.

Interface MLflow après démarrage du serveur : http://localhost:5000.

## 5. Registry

Les scripts du dossier `registry/` permettent de lister les versions, déplacer l'alias `champion`, charger le champion depuis MLflow ou exporter le champion vers `api/model/model.joblib`.

Exemples :

```bash
python -m registry.enregistrer_modele
python -m registry.load_champion
python -m registry.exporter_modele
python -m registry.deplacer_alias 2
```

## 6. API FastAPI

Après l'entraînement (ou avec l'artefact bootstrap fourni) :

```bash
uvicorn api.main:app --reload
```

- `GET /health` : état du service et présence du fichier modèle.
- `POST /predict` : validation stricte des 13 champs, prédiction binaire et probabilité estimée.
- Documentation interactive : http://127.0.0.1:8000/docs.

Exemple JSON :

```json
{
  "age": 55, "sex": 1, "cp": 0, "trestbps": 140, "chol": 250,
  "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
  "oldpeak": 1.5, "slope": 1, "ca": 0, "thal": 2
}
```

Les plages de validation sont des contrôles de saisie plausibles pour le dataset, pas des seuils cliniques.

## 7. Tests

```bash
python -m pytest tests/ -v
```

Les tests couvrent `/health`, une prédiction, les champs manquants, types incorrects, valeurs hors plage, champs supplémentaires et l'absence de modèle.

## 8. Docker et Docker Compose

Depuis la racine, le TP5 demande de démarrer MLflow, d'y enregistrer le modèle, puis de démarrer l'API (le Registry du conteneur est vide au premier lancement).

```powershell
# 1. Démarrer uniquement le serveur MLflow
docker compose -f docker/docker-compose.yml up -d mlflow

# 2. Dans le même terminal PowerShell, envoyer les runs et le modèle au serveur MLflow
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m training.train_mlflow
Remove-Item Env:MLFLOW_TRACKING_URI

# 3. Démarrer l'API, qui charge models:/HeartDiseaseModel@champion
docker compose -f docker/docker-compose.yml up --build -d api

# 4. Vérifier les deux services
docker compose -f docker/docker-compose.yml ps
```

- API : http://localhost:8000/docs
- MLflow : http://localhost:5000
- Arrêt : `docker compose -f docker/docker-compose.yml down`
- Suppression des données MLflow persistées : ajouter `-v` à `down` (attention, cela supprime le volume et le Registry).

Pour un lancement local sans Docker, l'API charge `api/model/model.joblib`. Dans Compose, la variable `MODEL_URI` lui fait charger le champion depuis le Registry MLflow, conformément au TP5.

## 9. CI/CD

Le workflow `.github/workflows/ci.yml` se déclenche sur les push vers `develop` et les pull requests vers `develop`. Il installe les dépendances, entraîne et enregistre les modèles, exécute pytest, construit l'image Docker et publie l'image sur GHCR lors d'un push vers `develop`.

Image publiée : `ghcr.io/<owner>/heart-disease-mlops:latest` et tag SHA.

### Configuration Jenkins

1. Installer les plugins Pipeline, Git et GitHub.
2. Créer un Pipeline configuré « GitHub hook trigger for GITScm polling ».
3. Configurer le webhook du dépôt GitHub vers `https://<jenkins-url>/github-webhook/` avec le type de contenu `application/json`.
4. Vérifier que Jenkins dispose de Python 3.11, Docker et du droit d'accès au daemon Docker.
5. Le `Jenkinsfile` exécute checkout, installation, entraînement, tests et build Docker.

## 10. Structure

```text
.
├── .github/workflows/ci.yml
├── api/                 # FastAPI et modèle exporté
├── ci/                  # Entrée d'entraînement pour la CI
├── data/raw/            # Dataset
├── docker/              # Dockerfile et Compose
├── docs/                # Réflexion
├── k8s/                 # Bonus Kubernetes
├── notebooks/           # Exploration initiale
├── registry/            # Model Registry
├── tests/               # Tests API et CI
└── training/            # Entraînement MLflow et comparaison
```

## 11. Répartition du travail

La répartition doit être rendue visible dans Git (commits et branches des deux membres) et expliquée pendant la présentation. Les deux membres doivent être capables de répondre aux questions sur toute la chaîne.

## 12. Sécurité et limites

Aucun token, mot de passe ou fichier `.env` ne doit être commité. Le dépôt exclut les environnements virtuels, caches, bases MLflow et artefacts temporaires. Ne pas exposer MLflow ou l'API publiquement sans authentification, TLS et contrôles de sécurité adaptés.
