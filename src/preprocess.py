"""Clean, encode, and split symptom data for model training.

Usage:
    python -m src.preprocess

The script reads ``data/raw/dataset.csv`` and writes the train/test files,
label encoder, and feature-column order used by inference.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import (
    ENCODED_TARGET_COLUMN,
    FEATURE_COLUMNS_PATH,
    LABEL_ENCODER_PATH,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    SYMPTOMS,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_directories,
)

TARGET_ALIASES: Final[set[str]] = {
    "condition",
    "disease",
    "diagnosis",
    "prognosis",
}
BINARY_TEXT_VALUES: Final[dict[str, int]] = {
    "no": 0,
    "false": 0,
    "absent": 0,
    "negative": 0,
    "yes": 1,
    "true": 1,
    "present": 1,
    "positive": 1,
}
EMPTY_SYMPTOM_VALUES: Final[set[str]] = {"", "nan", "none", "null", "0"}


def canonicalize_name(value: object) -> str:
    """Convert a column or symptom name to a predictable snake_case identifier."""
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())
    return normalized.strip("_")


def find_target_column(columns: pd.Index) -> str:
    """Find a supported disease/condition target column in a raw dataset."""
    for column in columns:
        if canonicalize_name(column) in TARGET_ALIASES:
            return str(column)

    expected = ", ".join(sorted(TARGET_ALIASES))
    raise ValueError(
        "Could not find a target column. Use one of these names (case-insensitive): "
        f"{expected}."
    )


def coerce_binary(series: pd.Series, column_name: str) -> pd.Series:
    """Return a 0/1 version of a symptom column or raise for invalid values.

    Missing values represent an unreported symptom and are treated as absent (0).
    Positive numeric values and familiar affirmative text values become 1; zeros and
    familiar negative text values become 0.
    """
    text_values = series.astype("string").str.strip().str.lower()
    numeric_values = pd.to_numeric(series, errors="coerce")
    mapped_text = text_values.map(BINARY_TEXT_VALUES)
    converted = numeric_values.where(numeric_values.notna(), mapped_text)

    non_empty = series.notna() & ~text_values.isin(EMPTY_SYMPTOM_VALUES)
    invalid_mask = non_empty & converted.isna()
    if invalid_mask.any():
        examples = ", ".join(
            repr(value) for value in series.loc[invalid_mask].drop_duplicates().head(3)
        )
        raise ValueError(
            f"Symptom column '{column_name}' contains non-binary values: {examples}. "
            "Use 0/1, numeric values, or yes/no values."
        )

    return (converted.fillna(0) > 0).astype("int8")


def configured_symptom_features(raw_data: pd.DataFrame) -> pd.DataFrame | None:
    """Extract the project's fixed 16 symptoms if all are available in the data."""
    normalized_columns = {canonicalize_name(column): column for column in raw_data.columns}
    if not set(SYMPTOMS).issubset(normalized_columns):
        return None

    features = pd.DataFrame(index=raw_data.index)
    for symptom in SYMPTOMS:
        source_column = normalized_columns[symptom]
        features[symptom] = coerce_binary(raw_data[source_column], source_column)
    return features


def symptom_slot_features(raw_data: pd.DataFrame, target_column: str) -> pd.DataFrame | None:
    """One-hot encode Kaggle-style ``Symptom_1``, ``Symptom_2`` text columns.

    This allows the pipeline to use either the fixed 16-feature demonstration data
    or a disease-symptom dataset where each row stores symptoms in text slots.
    """
    symptom_columns = [
        str(column)
        for column in raw_data.columns
        if str(column) != target_column
        and re.fullmatch(r"symptom_?\d+", canonicalize_name(column))
    ]
    if not symptom_columns:
        return None

    normalized_values: list[pd.Series] = []
    for column in symptom_columns:
        values = raw_data[column].astype("string").fillna("").str.strip()
        normalized_values.append(values.map(canonicalize_name))

    all_names = sorted(
        {
            symptom_name
            for values in normalized_values
            for symptom_name in values.unique()
            if symptom_name not in EMPTY_SYMPTOM_VALUES
        }
    )
    if not all_names:
        raise ValueError("No usable symptom names were found in the Symptom_* columns.")

    features = pd.DataFrame(0, index=raw_data.index, columns=all_names, dtype="int8")
    for values in normalized_values:
        for symptom_name in values.unique():
            if symptom_name not in EMPTY_SYMPTOM_VALUES:
                features.loc[values == symptom_name, symptom_name] = 1
    return features


def generic_binary_features(raw_data: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Extract and normalize all non-target binary symptom columns in a dataset."""
    source_columns = [
        str(column)
        for column in raw_data.columns
        if str(column) != target_column
        and not canonicalize_name(column).startswith("unnamed")
    ]
    if not source_columns:
        raise ValueError("The dataset does not contain any feature columns.")

    output_names = [canonicalize_name(column) for column in source_columns]
    if len(output_names) != len(set(output_names)):
        raise ValueError("Feature names are not unique after cleaning their column names.")

    features = pd.DataFrame(index=raw_data.index)
    for source_column, output_name in zip(source_columns, output_names):
        features[output_name] = coerce_binary(raw_data[source_column], source_column)
    return features


def extract_features(raw_data: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, str]:
    """Choose the supported feature layout and return clean binary features."""
    configured_features = configured_symptom_features(raw_data)
    if configured_features is not None:
        return configured_features, "fixed 16-symptom schema"

    slot_features = symptom_slot_features(raw_data, target_column)
    if slot_features is not None:
        return slot_features, "Kaggle-style Symptom_* text-slot schema"

    return generic_binary_features(raw_data, target_column), "generic binary symptom schema"


def load_feature_columns(path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    """Load the exact feature order saved during preprocessing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Feature metadata was not found at {path}. Run 'python -m src.preprocess' first."
        )
    with path.open("r", encoding="utf-8") as file:
        columns = json.load(file)
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        raise ValueError(f"Feature metadata in {path} is invalid.")
    return columns


def preprocess_dataset(raw_path: Path = RAW_DATASET_PATH) -> dict[str, int]:
    """Clean raw data, encode labels, and save a stratified 80/20 train-test split.

    Args:
        raw_path: CSV dataset to preprocess. The default is the project raw dataset.

    Returns:
        Counts describing the cleaned dataset and train/test split.
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run 'python -m src.generate_data' first."
        )

    ensure_directories()
    raw_data = pd.read_csv(raw_path)
    raw_data = raw_data.dropna(axis=1, how="all")
    raw_data = raw_data.loc[
        :, ~raw_data.columns.astype(str).str.match(r"^Unnamed", case=False, na=False)
    ]
    if raw_data.empty:
        raise ValueError("The raw dataset is empty after removing empty columns.")

    target_source_column = find_target_column(raw_data.columns)
    features, schema_name = extract_features(raw_data, target_source_column)

    target = raw_data[target_source_column].astype("string").str.strip()
    valid_target_mask = target.notna() & ~target.str.lower().isin(EMPTY_SYMPTOM_VALUES)
    removed_missing_targets = int((~valid_target_mask).sum())
    cleaned = features.loc[valid_target_mask].copy()
    cleaned[TARGET_COLUMN] = target.loc[valid_target_mask].astype(str)

    before_duplicates = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_duplicates - len(cleaned)

    class_counts = cleaned[TARGET_COLUMN].value_counts()
    if class_counts.size < 3:
        raise ValueError("At least three condition classes are required for top-3 predictions.")
    if class_counts.min() < 2:
        too_small = class_counts[class_counts < 2].index.tolist()
        raise ValueError(
            "Each condition needs at least two rows for a stratified train/test split. "
            f"Too small: {too_small}"
        )

    label_encoder = LabelEncoder()
    cleaned[ENCODED_TARGET_COLUMN] = label_encoder.fit_transform(cleaned[TARGET_COLUMN])
    feature_columns = features.columns.tolist()

    train_data, test_data = train_test_split(
        cleaned[feature_columns + [ENCODED_TARGET_COLUMN]],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned[ENCODED_TARGET_COLUMN],
    )
    train_data = train_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    train_data.to_csv(PROCESSED_TRAIN_PATH, index=False)
    test_data.to_csv(PROCESSED_TEST_PATH, index=False)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    with FEATURE_COLUMNS_PATH.open("w", encoding="utf-8") as file:
        json.dump(feature_columns, file, indent=2)

    print("=" * 60)
    print("Step 3: Preprocessing")
    print("=" * 60)
    print(f"Raw data shape: {raw_data.shape}")
    print(f"Detected target column: {target_source_column}")
    print(f"Feature schema: {schema_name}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Rows removed for missing target: {removed_missing_targets}")
    print(f"Duplicate rows removed: {duplicates_removed}")
    print(f"Cleaned data shape: {cleaned.shape}")
    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print("\nEncoded condition mapping:")
    for encoded_value, condition in enumerate(label_encoder.classes_):
        print(f"  {encoded_value}: {condition}")
    print(f"\nSaved train data to: {PROCESSED_TRAIN_PATH}")
    print(f"Saved test data to: {PROCESSED_TEST_PATH}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PATH}")
    print(f"Saved feature order to: {FEATURE_COLUMNS_PATH}")

    return {
        "cleaned_rows": int(len(cleaned)),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "feature_count": int(len(feature_columns)),
        "duplicates_removed": int(duplicates_removed),
    }


def main() -> None:
    """Run preprocessing with the project's configured raw dataset path."""
    preprocess_dataset()


if __name__ == "__main__":
    main()
