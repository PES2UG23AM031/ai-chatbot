"""Train, evaluate, and save the intent classification pipeline."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.evaluate import (  # noqa: E402
    calculate_metrics,
    save_accuracy_comparison,
    save_confusion_matrix,
    save_intent_distribution,
    write_training_report,
)
from backend.app.ml.preprocess import ensure_nltk_data, preprocess_many, preprocess_text  # noqa: E402
from backend.app.ml.vectorizer import build_tfidf_vectorizer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATASET_PATH = PROJECT_ROOT / "datasets" / "college_faq.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METADATA_PATH = MODELS_DIR / "training_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate the custom college FAQ dataset."""

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    df = pd.read_csv(dataset_path, encoding="utf-8")
    required_columns = {"intent", "question", "answer"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    if df[list(required_columns)].isna().any().any():
        raise ValueError("Dataset contains missing values in intent, question, or answer.")
    df = df.drop_duplicates(subset=["intent", "question", "answer"]).copy()
    if df.empty:
        raise ValueError("Dataset is empty after validation.")
    logger.info("Loaded dataset with %s rows and %s intents.", len(df), df["intent"].nunique())
    return df


def build_models() -> dict[str, Any]:
    """Return all classifiers required for comparison."""

    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }


def train_and_evaluate() -> dict[str, Any]:
    """Run the complete training, evaluation, artifact, and report pipeline."""

    start_time = time.perf_counter()
    ensure_nltk_data(download=True)
    preprocess_smoke = preprocess_text("How do I pay 2nd semester fees online?")
    if not preprocess_smoke:
        raise RuntimeError("Preprocessing validation failed; sample text produced no tokens.")

    df = load_dataset()
    df["processed_question"] = preprocess_many(df["question"].astype(str))
    if df["processed_question"].str.len().eq(0).any():
        raise ValueError("Preprocessing produced empty text for one or more questions.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["intent"])
    labels = label_encoder.classes_.tolist()

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        df["processed_question"],
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    vectorizer_configs = {
        "unigram (1, 1)": (1, 1),
        "unigram + bigram (1, 2)": (1, 2),
    }
    models = build_models()
    results: list[dict[str, Any]] = []
    trained: dict[str, dict[str, Any]] = {}

    for vectorizer_name, ngram_range in vectorizer_configs.items():
        vectorizer = build_tfidf_vectorizer(ngram_range=ngram_range)
        x_train = vectorizer.fit_transform(x_train_text)
        x_test = vectorizer.transform(x_test_text)
        for model_name, base_model in models.items():
            model = clone(base_model)
            run_name = f"{model_name} - {vectorizer_name}"
            logger.info("Training %s", run_name)
            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            metrics = calculate_metrics(y_test, y_pred, labels)
            results.append(
                {
                    "Model": model_name,
                    "Vectorizer": vectorizer_name,
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1 Score": metrics["f1_score"],
                }
            )
            trained[run_name] = {
                "model": model,
                "vectorizer": vectorizer,
                "metrics": metrics,
                "y_pred": y_pred,
                "vectorizer_name": vectorizer_name,
                "model_name": model_name,
            }

    comparison_df = pd.DataFrame(results).sort_values(
        by=["F1 Score", "Accuracy", "Precision", "Recall"],
        ascending=False,
    )
    best_row = comparison_df.iloc[0]
    best_run_name = f"{best_row['Model']} - {best_row['Vectorizer']}"
    best = trained[best_run_name]
    training_time = time.perf_counter() - start_time

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], MODEL_PATH)
    joblib.dump(best["vectorizer"], VECTORIZER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    save_accuracy_comparison(comparison_df, REPORTS_DIR / "accuracy_comparison.png")
    save_confusion_matrix(
        y_test,
        best["y_pred"],
        labels,
        REPORTS_DIR / "confusion_matrix_best_model.png",
        f"Best Model Confusion Matrix: {best_run_name}",
    )
    save_intent_distribution(df, REPORTS_DIR / "intent_distribution.png")

    write_training_report(
        REPORTS_DIR / "model_training_report.md",
        dataset_size=len(df),
        intent_count=df["intent"].nunique(),
        train_size=len(x_train_text),
        test_size=len(x_test_text),
        vectorizer_details=str(best["vectorizer_name"]),
        comparison_df=comparison_df,
        best_model_name=str(best["model_name"]),
        best_metrics=best["metrics"],
        training_time_seconds=training_time,
    )

    metadata = {
        "dataset_path": str(DATASET_PATH),
        "dataset_size": int(len(df)),
        "intent_count": int(df["intent"].nunique()),
        "train_size": int(len(x_train_text)),
        "test_size": int(len(x_test_text)),
        "best_model": str(best["model_name"]),
        "best_vectorizer": str(best["vectorizer_name"]),
        "accuracy": float(best["metrics"]["accuracy"]),
        "precision": float(best["metrics"]["precision"]),
        "recall": float(best["metrics"]["recall"]),
        "f1_score": float(best["metrics"]["f1_score"]),
        "training_time_seconds": float(training_time),
        "labels": labels,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model artifacts to %s", MODELS_DIR)
    logger.info("Saved reports to %s", REPORTS_DIR)
    logger.info("Best run: %s", best_run_name)
    return {"metadata": metadata, "comparison": comparison_df.to_dict(orient="records")}


def main() -> None:
    """Command-line entry point."""

    try:
        output = train_and_evaluate()
    except Exception:
        logger.exception("Training failed.")
        raise
    metadata = output["metadata"]
    logger.info(
        "Training complete. Best model=%s, vectorizer=%s, weighted_f1=%.4f",
        metadata["best_model"],
        metadata["best_vectorizer"],
        metadata["f1_score"],
    )


if __name__ == "__main__":
    main()



