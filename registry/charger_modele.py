"""Load the local champion artifact exported by training."""
from pathlib import Path
import joblib
ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "api/model/model.joblib"
if not path.exists():
    raise SystemExit("Model missing. Run python -m training.train_mlflow first.")
model = joblib.load(path)
print("Local model loaded:", type(model).__name__)
