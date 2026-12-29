from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

# Initialisation de l'API
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API de prédiction des maladies cardiaques",
    version="1.0.0"
)

# Chargement du modèle
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "heart_disease_model.pkl"
model = joblib.load(MODEL_PATH)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Heart Disease API is running"
    }


class HeartData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


@app.post("/predict")
def predict(data: HeartData):
    input_data = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_data)

    return {
        "prediction": int(prediction[0]),
        "result": "Heart disease" if prediction[0] == 1 else "No heart disease"
    }