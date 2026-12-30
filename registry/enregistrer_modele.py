"""Print model versions available in the MLflow Model Registry."""
import os
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
for version in MlflowClient().search_model_versions("name='HeartDiseaseModel'"):
    print(f"version={version.version}, run_id={version.run_id}, status={version.status}")
