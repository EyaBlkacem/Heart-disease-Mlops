"""Alternative automatic MLflow logging example (TP3 autolog)."""
from pathlib import Path
import os
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

def main():
    data = pd.read_csv(ROOT / "data/raw/heart.csv")[FEATURES + ["target"]].drop_duplicates()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data.target, test_size=0.2, random_state=42, stratify=data.target)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("heart-disease-autolog")
    mlflow.sklearn.autolog(log_models=True)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RandomForestClassifier(n_estimators=200, random_state=42))
    with mlflow.start_run(run_name="RandomForest-autolog"):
        model.fit(X_train, y_train)
        print("Test accuracy:", model.score(X_test, y_test))

if __name__ == "__main__":
    main()
