from pathlib import Path
from typing import Any

import joblib


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def load_model(filename: str) -> Any:
    model_path = MODEL_DIR / filename
    if not model_path.exists():
        raise FileNotFoundError(f"Required model artifact not found: {model_path}")
    return joblib.load(model_path)
