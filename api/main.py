"""API FastAPI de prédiction des maladies cardiaques."""
from functools import lru_cache
import os
from pathlib import Path
from typing import Annotated

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "api" / "model" / "model.joblib"))
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MODEL_URI = os.getenv("MODEL_URI", "")

app = FastAPI(
    title="Heart Disease Prediction API",
    description=("API pédagogique. Une prédiction ne constitue pas un diagnostic médical "
                 "et ne remplace pas l'avis d'un professionnel de santé."),
    version="2.1.0",
)

class HeartData(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: Annotated[int, Field(ge=1, le=120)]
    sex: Annotated[int, Field(ge=0, le=1)]
    cp: Annotated[int, Field(ge=0, le=3)]
    trestbps: Annotated[int, Field(ge=50, le=250)]
    chol: Annotated[int, Field(ge=50, le=700)]
    fbs: Annotated[int, Field(ge=0, le=1)]
    restecg: Annotated[int, Field(ge=0, le=2)]
    thalach: Annotated[int, Field(ge=40, le=250)]
    exang: Annotated[int, Field(ge=0, le=1)]
    oldpeak: Annotated[float, Field(ge=0, le=10)]
    slope: Annotated[int, Field(ge=0, le=3)]
    ca: Annotated[int, Field(ge=0, le=4)]
    thal: Annotated[int, Field(ge=0, le=3)]

@lru_cache(maxsize=1)
def get_model():
    # En Docker Compose, charger le modèle champion depuis le Registry MLflow.
    if MODEL_URI:
        mlflow.set_tracking_uri(TRACKING_URI)
        return mlflow.sklearn.load_model(MODEL_URI)
    # En local/CI, charger le modèle exporté par le script d'entraînement.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modèle absent : {MODEL_PATH}. Lancez python -m training.train_mlflow."
        )
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "heart-disease-api",
            "model_source": "mlflow-registry" if MODEL_URI else str(MODEL_PATH),
            "model_available": bool(MODEL_URI) or MODEL_PATH.is_file()}

@app.post("/predict")
def predict(data: HeartData):
    try:
        model = get_model()
        input_data = pd.DataFrame([data.model_dump()])
        prediction = int(model.predict(input_data)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_data)[0][1])
        return {
            "prediction": prediction,
            "result": "Heart disease" if prediction == 1 else "No heart disease",
            "probability": probability,
            "disclaimer": "Educational prediction only; not a medical diagnosis."
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model unavailable. Check MLflow Registry and champion alias.") from exc
