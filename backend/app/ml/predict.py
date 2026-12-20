"""Prediction utilities for the trained intent classifier."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.preprocess import preprocess_text  # noqa: E402

logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
CONFIDENCE_THRESHOLD = 0.60

_MODEL: Any | None = None
_VECTORIZER: Any | None = None
_LABEL_ENCODER: Any | None = None


def load_artifacts() -> tuple[Any, Any, Any]:
    """Load trained model, vectorizer, and label encoder from disk."""

    global _MODEL, _VECTORIZER, _LABEL_ENCODER
    if _MODEL is None or _VECTORIZER is None or _LABEL_ENCODER is None:
        missing = [path for path in (MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing model artifact(s): {', '.join(str(path) for path in missing)}")
        _MODEL = joblib.load(MODEL_PATH)
        _VECTORIZER = joblib.load(VECTORIZER_PATH)
        _LABEL_ENCODER = joblib.load(LABEL_ENCODER_PATH)
        logger.info("Loaded ML artifacts from %s", MODELS_DIR)
    return _MODEL, _VECTORIZER, _LABEL_ENCODER


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Convert decision scores to a probability-like distribution."""

    scores = scores.astype(float)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    total = np.sum(exp_scores)
    if total == 0:
        return np.full_like(exp_scores, 1.0 / len(exp_scores), dtype=float)
    return exp_scores / total


def estimate_confidence(model: Any, features: Any, predicted_index: int) -> float:
    """Return probability or a calibrated estimate for models without probabilities."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        return float(np.max(probabilities))
    if hasattr(model, "decision_function"):
        scores = model.decision_function(features)
        scores_array = np.asarray(scores)
        if scores_array.ndim == 1:
            score = float(scores_array[0])
            return float(1.0 / (1.0 + np.exp(-abs(score))))
        class_scores = scores_array[0].astype(float)
        sorted_scores = np.sort(class_scores)
        margin = float(sorted_scores[-1] - sorted_scores[-2]) if len(sorted_scores) > 1 else abs(float(sorted_scores[-1]))
        return float(1.0 / (1.0 + np.exp(-3.0 * margin)))
    return 0.0


def predict_intent(text: str) -> dict[str, float | str]:
    """Predict an intent and confidence score for a student query.

    Returns UNKNOWN when the confidence is below 0.60.
    """

    if not text or not str(text).strip():
        return {"intent": "UNKNOWN", "confidence": 0.0}

    model, vectorizer, label_encoder = load_artifacts()
    processed = preprocess_text(text)
    if not processed:
        return {"intent": "UNKNOWN", "confidence": 0.0}

    features = vectorizer.transform([processed])
    predicted_encoded = int(model.predict(features)[0])
    confidence = estimate_confidence(model, features, predicted_encoded)
    if confidence < CONFIDENCE_THRESHOLD:
        return {"intent": "UNKNOWN", "confidence": round(confidence, 4)}

    intent = str(label_encoder.inverse_transform([predicted_encoded])[0])
    return {"intent": intent, "confidence": round(confidence, 4)}


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "How do I pay my semester fees?"
    print(predict_intent(query))

