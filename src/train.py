"""Train and tune baseline classifiers for symptom-condition prediction.

Usage:
    python -m src.train

The script preprocesses the raw data when required, compares four scikit-learn
classifiers with stratified five-fold cross-validation, tunes the best one by
macro F1, and saves the fitted pipeline to ``models/model.joblib``.
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    CV_FOLDS,
    ENCODED_TARGET_COLUMN,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.preprocess import load_feature_columns, preprocess_dataset

LOGGER = logging.getLogger(__name__)


def ensure_processed_data() -> None:
    """Create processed train/test data when the artifacts are absent."""
    if not PROCESSED_TRAIN_PATH.exists() or not PROCESSED_TEST_PATH.exists():
        LOGGER.info("Processed data not found; running preprocessing first.")
        preprocess_dataset()


def build_candidate_models() -> dict[str, BaseEstimator]:
    """Build baseline estimators, each using the project random seed where applicable."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2_000,
            random_state=RANDOM_STATE,
        ),
        "Bernoulli Naive Bayes": BernoulliNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def parameter_grid(model_name: str) -> dict[str, list[Any]]:
    """Return a small, beginner-friendly GridSearchCV grid for a candidate model."""
    grids: dict[str, dict[str, list[Any]]] = {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        "Bernoulli Naive Bayes": {
            "classifier__alpha": [0.01, 0.1, 0.5, 1.0, 2.0],
            "classifier__binarize": [0.0],
        },
        "Decision Tree": {
            "classifier__max_depth": [None, 4, 8, 12],
            "classifier__min_samples_leaf": [1, 2, 5],
            "classifier__class_weight": [None, "balanced"],
        },
        "Random Forest": {
            "classifier__n_estimators": [150, 300],
            "classifier__max_depth": [None, 8, 14],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": [None, "balanced"],
        },
    }
    return grids[model_name]


def compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    candidates: dict[str, BaseEstimator],
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate all baseline models using identical stratified cross-validation folds."""
    rows: list[dict[str, float | str]] = []
    scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}

    for name, estimator in candidates.items():
        pipeline = Pipeline([("classifier", estimator)])
        scores = cross_validate(
            pipeline,
            features,
            target,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        rows.append(
            {
                "model": name,
                "mean_cv_accuracy": float(scores["test_accuracy"].mean()),
                "std_cv_accuracy": float(scores["test_accuracy"].std()),
                "mean_cv_macro_f1": float(scores["test_macro_f1"].mean()),
                "std_cv_macro_f1": float(scores["test_macro_f1"].std()),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["mean_cv_macro_f1", "mean_cv_accuracy"], ascending=False
    ).reset_index(drop=True)


def train_model() -> tuple[Pipeline, pd.DataFrame, GridSearchCV]:
    """Compare, tune, fit, and save the strongest model pipeline.

    Returns:
        The fitted best pipeline, comparison table, and fitted grid search object.
    """
    ensure_directories()
    ensure_processed_data()
    feature_columns = load_feature_columns()
    train_data = pd.read_csv(PROCESSED_TRAIN_PATH)
    features = train_data[feature_columns]
    target = train_data[ENCODED_TARGET_COLUMN]

    candidates = build_candidate_models()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    comparison = compare_models(features, target, candidates, cv)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_name = str(comparison.loc[0, "model"])
    best_estimator = candidates[best_name]
    pipeline = Pipeline([("classifier", best_estimator)])
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid(best_name),
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(features, target)

    best_pipeline = search.best_estimator_
    joblib.dump(best_pipeline, MODEL_PATH)

    print("=" * 72)
    print("Step 4: Model Training")
    print("=" * 72)
    print("\n5-fold stratified cross-validation comparison:")
    print(
        comparison.to_string(
            index=False,
            formatters={
                "mean_cv_accuracy": "{:.4f}".format,
                "std_cv_accuracy": "{:.4f}".format,
                "mean_cv_macro_f1": "{:.4f}".format,
                "std_cv_macro_f1": "{:.4f}".format,
            },
        )
    )
    print(f"\nSelected model for tuning: {best_name}")
    print(f"Best GridSearchCV macro F1: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    print(f"\nSaved model pipeline to: {MODEL_PATH}")
    print(f"Saved comparison table to: {MODEL_COMPARISON_PATH}")

    return best_pipeline, comparison, search


def main() -> None:
    """Run the end-to-end model-training step."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_model()


if __name__ == "__main__":
    main()
