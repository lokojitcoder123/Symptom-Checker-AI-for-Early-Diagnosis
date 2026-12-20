"""Tests for the public symptom inference interface."""

from __future__ import annotations

import pytest

from src.config import FEATURE_COLUMNS_PATH, LABEL_ENCODER_PATH, MODEL_PATH
from src.predict import load_prediction_artifacts, predict_top3


@pytest.fixture(scope="module", autouse=True)
def trained_prediction_artifacts() -> None:
    """Require existing trained artifacts so tests never silently train a model."""
    required_paths = (MODEL_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH)
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        pytest.fail(
            "Prediction artifacts are missing. Run 'python -m src.train' before tests. "
            f"Missing: {', '.join(missing)}"
        )
    load_prediction_artifacts.cache_clear()


def test_predict_top3_returns_exactly_three_items() -> None:
    """A five-class model must return precisely the requested top three conditions."""
    results = predict_top3(["fever", "cough", "fatigue"])
    assert len(results) == 3
    assert all(isinstance(condition, str) for condition, _ in results)


def test_probabilities_are_valid_floats() -> None:
    """Returned prediction scores must be usable probability values."""
    results = predict_top3(["runny_nose", "sneezing", "itchy_eyes"])
    assert all(isinstance(probability, float) for _, probability in results)
    assert all(0.0 <= probability <= 1.0 for _, probability in results)


def test_probabilities_are_sorted_descending() -> None:
    """The most likely condition must be first in the top-three list."""
    results = predict_top3(["fever", "chills", "body_ache"])
    probabilities = [probability for _, probability in results]
    assert probabilities == sorted(probabilities, reverse=True)


def test_unknown_symptom_raises_clear_value_error() -> None:
    """Unknown symptom names should never be silently ignored."""
    with pytest.raises(ValueError, match="Unknown symptom name"):
        predict_top3(["fever", "made_up_symptom"])


def test_empty_symptom_list_is_handled_gracefully() -> None:
    """An empty selection produces a valid all-zero symptom-profile prediction."""
    results = predict_top3([])
    assert len(results) == 3
    assert all(0.0 <= probability <= 1.0 for _, probability in results)
