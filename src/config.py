"""Shared configuration for the Symptom Checker AI project."""

from pathlib import Path

# Project locations.  pathlib keeps the project portable across Windows, macOS, and Linux.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Data and model artifacts.
RAW_DATASET_PATH = RAW_DATA_DIR / "dataset.csv"
PROCESSED_TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
PROCESSED_TEST_PATH = PROCESSED_DATA_DIR / "test.csv"
MODEL_PATH = MODELS_DIR / "model.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
FEATURE_COLUMNS_PATH = MODELS_DIR / "feature_columns.json"
METRICS_PATH = MODELS_DIR / "metrics.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"

# Column names used in cleaned and processed data.
TARGET_COLUMN = "condition"
ENCODED_TARGET_COLUMN = "condition_encoded"

# The 16 binary symptoms used by the demonstration dataset.
SYMPTOMS = [
    "fever",
    "cough",
    "sore_throat",
    "runny_nose",
    "sneezing",
    "headache",
    "body_ache",
    "fatigue",
    "chills",
    "shortness_of_breath",
    "loss_of_smell",
    "loss_of_taste",
    "nausea",
    "itchy_eyes",
    "chest_pain",
    "diarrhea",
]

# Conditions represented by the synthetic fallback dataset.
CONDITIONS = [
    "Common Cold",
    "Flu",
    "Allergy",
    "COVID-like Illness",
    "Healthy",
]

# Reproducibility and evaluation settings.
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def ensure_directories() -> None:
    """Create all project directories used by scripts and saved artifacts."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
