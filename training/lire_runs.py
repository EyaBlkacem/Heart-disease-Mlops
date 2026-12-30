"""Display and compare MLflow runs from the project experiment."""
import os
from pathlib import Path
import mlflow

ROOT = Path(__file__).resolve().parents[1]
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
experiment = mlflow.get_experiment_by_name("heart-disease-classification")
if experiment is None:
    raise SystemExit("No runs found. Execute: python -m training.train_mlflow")
runs = mlflow.search_runs([experiment.experiment_id], order_by=["metrics.f1 DESC"])
columns = [c for c in ["tags.mlflow.runName", "metrics.accuracy", "metrics.precision",
                       "metrics.recall", "metrics.f1", "metrics.roc_auc", "run_id"] if c in runs]
print(runs[columns].to_string(index=False))
