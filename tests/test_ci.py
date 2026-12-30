from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_dataset_schema():
    data = pd.read_csv(ROOT / "data/raw/heart.csv")
    expected = {"age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"}
    assert expected.issubset(data.columns)
    assert data["target"].dropna().isin([0, 1]).all()

def test_trained_model_artifact_exists():
    model_path = ROOT / "api/model/model.joblib"
    assert model_path.is_file()
    assert hasattr(joblib.load(model_path), "predict")


def test_model_can_predict_one_row():
    model = joblib.load(ROOT / "api/model/model.joblib")
    sample = pd.read_csv(ROOT / "data/raw/heart.csv").iloc[[0]]
    features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    prediction = model.predict(sample[features])
    assert int(prediction[0]) in (0, 1)
