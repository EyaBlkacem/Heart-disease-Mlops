"""Export the MLflow champion to api/model/model.joblib."""
import os
from pathlib import Path
import joblib
import mlflow.sklearn
ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
model = mlflow.sklearn.load_model("models:/HeartDiseaseModel@champion")
destination = ROOT / "api/model/model.joblib"
destination.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, destination)
print(f"Exported champion to {destination}")
