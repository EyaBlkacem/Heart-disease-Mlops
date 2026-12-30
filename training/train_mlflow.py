"""Train and compare Logistic Regression and Random Forest with MLflow tracking."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "heart.csv"
MODEL_DIR = ROOT / "api" / "model"
MODEL_NAME = "HeartDiseaseModel"
TARGET = "target"
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


def build_models():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    prep = ColumnTransformer([("numeric", numeric, FEATURES)], remainder="drop")
    return {
        "LogisticRegression": Pipeline([("preprocess", prep),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))]),
        "RandomForest": Pipeline([("preprocess", prep),
            ("classifier", RandomForestClassifier(n_estimators=300, max_depth=None,
                min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    data = data[FEATURES + [TARGET]].drop_duplicates().dropna(subset=[TARGET])
    X, y = data[FEATURES], data[TARGET].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("The target must contain both classes 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("heart-disease-classification")

    results = []
    for name, model in build_models().items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            prob = model.predict_proba(X_test)[:, 1]
            metrics = {
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, prob),
            }
            mlflow.log_params({"model": name, "test_size": args.test_size,
                               "random_state": args.random_state,
                               "n_samples_after_deduplication": len(data)})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
    model,
    name="model",
    serialization_format="cloudpickle",
    registered_model_name=MODEL_NAME
)
            results.append({"name": name, "run_id": run.info.run_id,
                            "metrics": metrics, "model": model})

    # Champion is selected using test F1; recall is also reported because false negatives matter.
    champion = max(results, key=lambda item: (item["metrics"]["f1"], item["metrics"]["recall"]))
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    champion_version = max(
        (v for v in versions if v.run_id == champion["run_id"]),
        key=lambda v: int(v.version)
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", champion_version.version)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion["model"], MODEL_DIR / "model.joblib")
    summary = [{"model": r["name"], "run_id": r["run_id"], **r["metrics"]} for r in results]
    (ROOT / "training" / "comparison.json").write_text(json.dumps({
        "selection_metric": "f1", "champion": champion["name"], "results": summary
    }, indent=2), encoding="utf-8")
    print(json.dumps({"champion": champion["name"], "metrics": champion["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
