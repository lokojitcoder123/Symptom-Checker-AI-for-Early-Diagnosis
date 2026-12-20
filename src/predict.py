"""Inference helpers for top-three symptom-condition predictions.

Usage:
    python -m src.predict fever cough fatigue

Predictions are preliminary educational insights only and never a diagnosis.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.config import FEATURE_COLUMNS_PATH, LABEL_ENCODER_PATH, MODEL_PATH


def normalize_symptom_name(symptom: str) -> str:
    """Normalize user symptom text to the snake_case names used in model metadata."""
    return "_".join(symptom.strip().lower().replace("-", " ").split())


@lru_cache(maxsize=1)
def load_prediction_artifacts() -> tuple[Pipeline, LabelEncoder, tuple[str, ...]]:
    """Load the fitted pipeline and metadata once per Python process."""
    required_paths = (MODEL_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH)
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Model artifacts are missing. Run 'python -m src.train' first. Missing: "
            + ", ".join(missing)
        )

    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    with FEATURE_COLUMNS_PATH.open("r", encoding="utf-8") as file:
        feature_columns = tuple(json.load(file))

    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved model does not support probability predictions.")
    return model, label_encoder, feature_columns


def predict_top3(symptoms: list[str]) -> list[tuple[str, float]]:
    """Return the three likeliest conditions for selected symptom names.

    Args:
        symptoms: Zero or more symptom names. Names are case-insensitive and may
            use spaces, hyphens, or underscores.

    Returns:
        Exactly three ``(condition, probability)`` pairs in descending probability
        order. An empty list is valid and is evaluated as an all-zero symptom vector.

    Raises:
        TypeError: If ``symptoms`` is not a list of strings.
        ValueError: If a symptom does not match a feature used by the trained model.
    """
    if not isinstance(symptoms, list) or not all(isinstance(item, str) for item in symptoms):
        raise TypeError("symptoms must be a list of symptom-name strings.")

    model, label_encoder, feature_columns = load_prediction_artifacts()
    normalized_symptoms = [normalize_symptom_name(item) for item in symptoms]
    unknown_symptoms = sorted(set(normalized_symptoms) - set(feature_columns))
    if unknown_symptoms:
        available = ", ".join(feature_columns)
        raise ValueError(
            f"Unknown symptom name(s): {', '.join(unknown_symptoms)}. "
            f"Available symptoms: {available}."
        )

    input_row = pd.DataFrame(
        [[int(feature in normalized_symptoms) for feature in feature_columns]],
        columns=list(feature_columns),
    )
    probabilities = model.predict_proba(input_row)[0]
    condition_names = label_encoder.inverse_transform(model.classes_)
    predictions = sorted(
        zip(condition_names, probabilities), key=lambda pair: float(pair[1]), reverse=True
    )[:3]
    return [(str(condition), float(probability)) for condition, probability in predictions]


def main() -> None:
    """Print top-three predictions for symptoms supplied as command-line arguments."""
    parser = argparse.ArgumentParser(description="Get preliminary top-three condition insights.")
    parser.add_argument("symptoms", nargs="*", help="Selected symptom names, separated by spaces.")
    args = parser.parse_args()

    results = predict_top3(args.symptoms)
    print("Preliminary insight only — this is not a medical diagnosis.\n")
    if not args.symptoms:
        print("No symptoms supplied; using an all-zero symptom profile.\n")
    for rank, (condition, probability) in enumerate(results, start=1):
        print(f"{rank}. {condition}: {probability:.1%}")


if __name__ == "__main__":
    main()
