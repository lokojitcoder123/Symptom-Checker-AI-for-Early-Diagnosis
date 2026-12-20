"""Evaluate the trained model and save metrics and diagnostic visualizations.

Usage:
    python -m src.evaluate

The script reports holdout metrics, creates a confusion matrix and model-specific
symptom-influence chart, and writes machine-readable metrics to ``models``.
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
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

# A non-interactive backend lets this script save images on machines without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    ENCODED_TARGET_COLUMN,
    FIGURES_DIR,
    LABEL_ENCODER_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PROCESSED_TEST_PATH,
    ensure_directories,
)
from src.preprocess import load_feature_columns
from src.train import train_model

# The chart colors follow the project's single-hue sequential and blue/red diverging scheme.
PRIMARY_BLUE = "#257de0"
INK = "#191919"
GRID = "#e7e7e7"


def ensure_model_artifacts() -> None:
    """Train the model if inference artifacts have not been created yet."""
    required_paths = (MODEL_PATH, LABEL_ENCODER_PATH, PROCESSED_TEST_PATH, MODEL_COMPARISON_PATH)
    if not all(path.exists() for path in required_paths):
        print("Required model artifacts not found; training the model first.")
        train_model()


def save_confusion_matrix(
    actual: pd.Series,
    predicted: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Save an annotated confusion-matrix heatmap for the holdout split."""
    matrix = confusion_matrix(actual, predicted, labels=np.arange(len(labels)))
    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(PRIMARY_BLUE, as_cmap=True),
        cbar_kws={"label": "Number of test examples"},
        square=True,
        linewidths=1,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set_title("Holdout Confusion Matrix", color=INK, pad=14, weight="bold")
    axis.set_xlabel("Predicted condition", color=INK)
    axis.set_ylabel("Actual condition", color=INK)
    axis.tick_params(axis="x", rotation=35, colors=INK)
    axis.tick_params(axis="y", rotation=0, colors=INK)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def calculate_feature_influence(model: Any, feature_columns: list[str]) -> tuple[np.ndarray, str, str]:
    """Extract a model-appropriate global symptom influence measure.

    Random forests expose feature importances, logistic regression exposes
    coefficients, and BernoulliNB exposes log-probabilities. The latter is shown
    as the range across conditions, which highlights symptoms that most separate
    the learned condition distributions.
    """
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        return (
            np.asarray(classifier.feature_importances_),
            "Feature Importance",
            "Random Forest feature importance",
        )
    if hasattr(classifier, "coef_"):
        return (
            np.mean(np.abs(np.asarray(classifier.coef_)), axis=0),
            "Mean Absolute Coefficient",
            "Mean absolute logistic-regression coefficient",
        )
    if hasattr(classifier, "feature_log_prob_"):
        log_probability_range = np.ptp(np.asarray(classifier.feature_log_prob_), axis=0)
        return (
            log_probability_range,
            "Log-Probability Range",
            "BernoulliNB symptom evidence variation across conditions",
        )
    raise TypeError(
        f"Cannot derive a global feature influence plot from {type(classifier).__name__}."
    )


def save_feature_influence_plot(model: Any, feature_columns: list[str]) -> str:
    """Save a ranked horizontal bar chart of the 12 strongest symptom signals."""
    values, x_label, chart_title = calculate_feature_influence(model, feature_columns)
    display_count = min(12, len(feature_columns))
    ranking = np.argsort(values)[-display_count:]
    ranked_values = values[ranking]
    ranked_features = np.array(feature_columns)[ranking]

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(
        ranked_features,
        ranked_values,
        color=PRIMARY_BLUE,
        edgecolor="none",
        height=0.58,
    )
    axis.set_title(chart_title, color=INK, pad=12, weight="bold")
    axis.set_xlabel(x_label, color=INK)
    axis.set_ylabel("Symptom", color=INK)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(colors=INK)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "feature_influence.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    return x_label


def evaluate_model() -> dict[str, Any]:
    """Evaluate saved model artifacts against the held-out test dataset.

    Returns:
        A JSON-serializable dictionary of model metadata and holdout metrics.
    """
    ensure_directories()
    ensure_model_artifacts()

    feature_columns = load_feature_columns()
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    test_data = pd.read_csv(PROCESSED_TEST_PATH)
    actual = test_data[ENCODED_TARGET_COLUMN]
    predicted = model.predict(test_data[feature_columns])

    model_classes = np.asarray(model.classes_)
    display_labels = label_encoder.inverse_transform(model_classes)
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_macro": float(precision_score(actual, predicted, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(actual, predicted, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(actual, predicted, average="macro", zero_division=0)),
    }
    report = classification_report(
        actual,
        predicted,
        labels=model_classes,
        target_names=display_labels,
        digits=3,
        zero_division=0,
    )

    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    selected_model = str(comparison.iloc[0]["model"])
    save_confusion_matrix(actual, predicted, display_labels)
    influence_measure = save_feature_influence_plot(model, feature_columns)

    results: dict[str, Any] = {
        "selected_model": selected_model,
        "test_metrics": metrics,
        "feature_influence_measure": influence_measure,
        "test_examples": int(len(test_data)),
        "feature_count": int(len(feature_columns)),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("=" * 60)
    print("Step 5: Model Evaluation")
    print("=" * 60)
    print(f"Selected model: {selected_model}")
    print("\nHoldout metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    print("\nClassification report:")
    print(report)
    print(f"Confusion matrix saved to: {FIGURES_DIR / 'confusion_matrix.png'}")
    print(f"Feature influence plot saved to: {FIGURES_DIR / 'feature_influence.png'}")
    print(f"Metrics JSON saved to: {METRICS_PATH}")

    return results


def main() -> None:
    """Run model evaluation on the current saved training artifacts."""
    evaluate_model()


if __name__ == "__main__":
    main()
