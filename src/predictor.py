import json
from pathlib import Path

import joblib
import pandas as pd


class Predictor:
    """Loads the trained model + metadata once, and serves predictions.
    Instantiated a single time at app startup (see main.py lifespan)."""

    def __init__(self, model_path: Path, metadata_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. Run `python train.py` first."
            )
        self.model = joblib.load(model_path)

        with open(metadata_path) as f:
            self.metadata = json.load(f)

        self.class_names = self.metadata["class_names"]
        self.feature_names = self.metadata["feature_names"]

    def predict(self, features: list[float]) -> tuple[str, float]:
        X = pd.DataFrame([features], columns=self.feature_names)
        pred_idx = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        label = self.class_names[pred_idx]
        confidence = float(max(proba))
        return label, confidence

    def is_ready(self) -> bool:
        return self.model is not None