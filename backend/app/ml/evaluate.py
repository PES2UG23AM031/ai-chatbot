"""Model evaluation and reporting utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Calculate weighted classification metrics and detailed report."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=labels,
            zero_division=0,
            output_dict=True,
        ),
        "classification_report_text": classification_report(
            y_true,
            y_pred,
            target_names=labels,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Save a confusion matrix heatmap image."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred)
    size = max(12, min(30, len(labels) * 0.35))
    plt.figure(figsize=(size, size))
    plt.imshow(matrix, interpolation="nearest", aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Predicted Intent")
    plt.ylabel("Actual Intent")
    plt.xticks(np.arange(len(labels)), labels, rotation=90, fontsize=6)
    plt.yticks(np.arange(len(labels)), labels, fontsize=6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()
    logger.info("Saved confusion matrix: %s", output_path)


def save_accuracy_comparison(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart comparing model accuracy and weighted F1 score."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = comparison_df.groupby("Model")[["Accuracy", "F1 Score"]].mean().sort_values("Accuracy", ascending=False)
    x = np.arange(len(plot_df))
    width = 0.36
    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, plot_df["Accuracy"], width, label="Accuracy")
    plt.bar(x + width / 2, plot_df["F1 Score"], width, label="F1 Score")
    plt.ylim(0, 1.05)
    plt.xticks(x, plot_df.index, rotation=20, ha="right")
    plt.ylabel("Score")
    plt.title("Model Accuracy and Weighted F1 Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    logger.info("Saved accuracy comparison: %s", output_path)


def save_intent_distribution(df: pd.DataFrame, output_path: Path) -> None:
    """Save an intent distribution chart."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = df["intent"].value_counts().sort_values(ascending=True)
    plt.figure(figsize=(14, 12))
    plt.barh(np.arange(len(counts)), counts.values)
    plt.yticks(np.arange(len(counts)), counts.index)
    plt.title("Intent Distribution")
    plt.xlabel("Question Count")
    plt.ylabel("Intent")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    logger.info("Saved intent distribution: %s", output_path)


def write_training_report(
    output_path: Path,
    dataset_size: int,
    intent_count: int,
    train_size: int,
    test_size: int,
    vectorizer_details: str,
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_metrics: dict[str, Any],
    training_time_seconds: float,
) -> None:
    """Write the Markdown model training report."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_md = _dataframe_to_markdown(comparison_df)
    report = f"""# Model Training Report

## Dataset

- Dataset size: {dataset_size}
- Number of intents: {intent_count}
- Train/Test split: {train_size} training samples / {test_size} testing samples
- Split strategy: 80% training and 20% testing with stratified sampling

## Preprocessing Steps

1. Lowercase conversion
2. Punctuation removal
3. Number removal
4. Special character removal
5. Extra space cleanup
6. NLTK tokenization
7. Stopword removal
8. WordNet lemmatization

## Vectorization

- Feature extractor: TF-IDF Vectorizer
- Experiments: unigram `(1, 1)` and unigram + bigram `(1, 2)`
- Selected configuration: {vectorizer_details}

## Model Comparison

{comparison_md}

## Best Model

- Best model: {best_model_name}
- Accuracy: {best_metrics["accuracy"]:.4f}
- Precision: {best_metrics["precision"]:.4f}
- Recall: {best_metrics["recall"]:.4f}
- F1 Score: {best_metrics["f1_score"]:.4f}
- Training time: {training_time_seconds:.2f} seconds

## Classification Report

```text
{best_metrics["classification_report_text"]}
```
"""
    output_path.write_text(report, encoding="utf-8")
    logger.info("Saved training report: %s", output_path)

def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional packages."""

    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)

