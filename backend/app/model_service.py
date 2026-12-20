"""Load and serve the trained intent-classification artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .config import (
    FAQ_CSV_PATH,
    LABEL_ENCODER_PATH,
    METRICS_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
)
from .preprocessing import preprocess_text


class IntentModelService:
    def __init__(self) -> None:
        self.model: Any | None = None
        self.vectorizer: Any | None = None
        self.label_encoder: Any | None = None
        self.metrics: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if MODEL_PATH.exists() and VECTORIZER_PATH.exists() and LABEL_ENCODER_PATH.exists():
            self.model = joblib.load(MODEL_PATH)
            self.vectorizer = joblib.load(VECTORIZER_PATH)
            self.label_encoder = joblib.load(LABEL_ENCODER_PATH)
        if METRICS_PATH.exists():
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def _confidence(self, features: Any) -> float:
        if self.model is None:
            return 0.0
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
            return float(np.max(probabilities))
        if hasattr(self.model, "decision_function"):
            scores = np.asarray(self.model.decision_function(features), dtype=float).reshape(-1)
            scores = scores - np.max(scores)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum() or 1.0
            return float(np.max(probabilities))
        return 0.5

    def predict(self, message: str) -> tuple[str, float]:
        if self.model is None or self.vectorizer is None or self.label_encoder is None:
            raise RuntimeError("Model is not trained. Run the training endpoint or scripts/train_model.py first.")
        processed = preprocess_text(message)
        features = self.vectorizer.transform([processed])
        encoded_intent = self.model.predict(features)[0]
        intent = str(self.label_encoder.inverse_transform([encoded_intent])[0])
        return intent, round(self._confidence(features), 4)


def train_model(dataset_path: Path = FAQ_CSV_PATH) -> dict[str, Any]:
    """Train using the canonical ML pipeline and return API-friendly metrics."""
    from .ml.train import train_and_evaluate

    result = train_and_evaluate()
    metadata = result["metadata"]
    comparison = result["comparison"]
    compared_models: dict[str, dict[str, float]] = {}
    for row in comparison:
        key = f"{row['Model']} - {row['Vectorizer']}"
        compared_models[key] = {
            "accuracy": float(row["Accuracy"]),
            "macro_f1": float(row["F1 Score"]),
        }
    return {
        "best_model": str(metadata["best_model"]),
        "accuracy": float(metadata["accuracy"]),
        "macro_f1": float(metadata["f1_score"]),
        "compared_models": compared_models,
    }
