"""Register the exported local champion artifact in MLflow."""
import os
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "api/model/model.joblib"
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
if not MODEL_PATH.exists():
    raise SystemExit("Model missing. Run python -m training.train_mlflow first.")
model = joblib.load(MODEL_PATH)
with mlflow.start_run(run_name="register-local-champion"):
    mlflow.sklearn.log_model(model, artifact_path="model",
                             registered_model_name="HeartDiseaseModel")
