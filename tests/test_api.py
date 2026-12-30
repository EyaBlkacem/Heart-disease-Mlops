import numpy as np
import pytest
from fastapi.testclient import TestClient
from api.main import app, get_model

client = TestClient(app)
VALID_DATA = {
    "age": 55, "sex": 1, "cp": 0, "trestbps": 140, "chol": 250,
    "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
    "oldpeak": 1.5, "slope": 1, "ca": 0, "thal": 2
}

class FakeModel:
    def predict(self, frame):
        assert len(frame) == 1
        return np.array([1])
    def predict_proba(self, frame):
        return np.array([[0.2, 0.8]])

def setup_function():
    get_model.cache_clear()

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict(monkeypatch):
    monkeypatch.setattr("api.main.get_model", lambda: FakeModel())
    response = client.post("/predict", json=VALID_DATA)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["result"] == "Heart disease"
    assert response.json()["probability"] == pytest.approx(0.8)

@pytest.mark.parametrize("payload", [
    {}, {**VALID_DATA, "age": "invalid"},
    {**VALID_DATA, "age": 0}, {**VALID_DATA, "sex": 2},
    {**VALID_DATA, "unknown": 1},
])
def test_invalid_input(payload):
    assert client.post("/predict", json=payload).status_code == 422

def test_missing_model_returns_503(monkeypatch):
    def missing():
        raise FileNotFoundError("missing model")
    monkeypatch.setattr("api.main.get_model", missing)
    response = client.post("/predict", json=VALID_DATA)
    assert response.status_code == 503
