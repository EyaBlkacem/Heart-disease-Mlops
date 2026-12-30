"""Move the champion alias to an explicit model version."""
import argparse, os
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
parser = argparse.ArgumentParser()
parser.add_argument("version", help="Registered model version")
args = parser.parse_args()
MlflowClient().set_registered_model_alias("HeartDiseaseModel", "champion", args.version)
print(f"Alias champion -> version {args.version}")
