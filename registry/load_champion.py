"""Load the registered champion model from MLflow."""
import os
from pathlib import Path
import mlflow.sklearn
ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
model = mlflow.sklearn.load_model("models:/HeartDiseaseModel@champion")
print("Champion model loaded successfully:", type(model).__name__)
