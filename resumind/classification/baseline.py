"""TF-IDF + Logistic Regression baseline for resume job-category classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from resumind.classification.data import clean_text
from resumind.classification.metrics import classification_metrics

MODEL_NAME = "tfidf_logreg"
ARTIFACT_RELATIVE_DIR = Path("resumind/classification/artifacts")
MODEL_ARTIFACT_RELATIVE_PATH = ARTIFACT_RELATIVE_DIR / f"{MODEL_NAME}.joblib"
MODEL_CARD_RELATIVE_PATH = ARTIFACT_RELATIVE_DIR / f"{MODEL_NAME}_model_card.json"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / MODEL_ARTIFACT_RELATIVE_PATH.name
DEFAULT_MODEL_CARD_PATH = Path(__file__).resolve().parent / "artifacts" / MODEL_CARD_RELATIVE_PATH.name
DEFAULT_VALIDATION_METRICS_PATH = Path("reports/classification") / f"{MODEL_NAME}_validation.json"

DEFAULT_MAX_FEATURES = 50_000
DEFAULT_MIN_DF = 2
DEFAULT_NGRAM_RANGE = (1, 2)
DEFAULT_C_VALUES = (0.5, 1.0, 2.0)
DEFAULT_CLASS_WEIGHTS = (None, "balanced")
DEFAULT_CV_FOLDS = 3


@dataclass
class BaselineTrainingResult:
    """A fitted baseline plus the settings that produced it."""

    model: Pipeline
    labels: list[str]
    best_params: dict[str, Any]
    cv_macro_f1: float | None
    train_rows: int
    tuned: bool


def build_baseline_pipeline(
    *,
    C: float = 1.0,
    class_weight: str | None = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: int = DEFAULT_MIN_DF,
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE,
    seed: int = 42,
) -> Pipeline:
    """Create an unfitted TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    strip_accents="unicode",
                    lowercase=True,
                    stop_words="english",
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=2_000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def _validate_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    cleaned = frame[["text", "label"]].copy()
    cleaned["text"] = cleaned["text"].astype(str)
    cleaned["label"] = cleaned["label"].astype(str)
    if cleaned.empty:
        raise ValueError(f"{name} must not be empty")
    return cleaned


def _model_labels(model: Pipeline) -> list[str]:
    classifier = model.named_steps["clf"]
    return [str(label) for label in classifier.classes_]


def train_baseline(
    train: pd.DataFrame,
    *,
    seed: int = 42,
    tune: bool = True,
    C: float = 1.0,
    class_weight: str | None = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: int = DEFAULT_MIN_DF,
    ngram_range: tuple[int, int] = DEFAULT_NGRAM_RANGE,
    c_values: tuple[float, ...] = DEFAULT_C_VALUES,
    class_weights: tuple[str | None, ...] = DEFAULT_CLASS_WEIGHTS,
    cv_folds: int = DEFAULT_CV_FOLDS,
) -> BaselineTrainingResult:
    """Fit the baseline, optionally tuning C and class_weight on the training set."""
    training_data = _validate_frame(train, "train")
    if training_data["label"].nunique() < 2:
        raise ValueError("train must contain at least two categories")

    pipeline = build_baseline_pipeline(
        C=C,
        class_weight=class_weight,
        max_features=max_features,
        min_df=min_df,
        ngram_range=ngram_range,
        seed=seed,
    )

    if tune:
        parameter_grid = {
            "clf__C": list(c_values),
            "clf__class_weight": list(class_weights),
        }
        cross_validation = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=seed,
        )
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="f1_macro",
            cv=cross_validation,
            n_jobs=1,
            refit=True,
        )
        search.fit(training_data["text"], training_data["label"])
        model = search.best_estimator_
        best_params = dict(search.best_params_)
        cv_macro_f1 = float(search.best_score_)
    else:
        model = pipeline
        model.fit(training_data["text"], training_data["label"])
        best_params = {
            "clf__C": model.named_steps["clf"].C,
            "clf__class_weight": model.named_steps["clf"].class_weight,
        }
        cv_macro_f1 = None

    return BaselineTrainingResult(
        model=model,
        labels=_model_labels(model),
        best_params=best_params,
        cv_macro_f1=cv_macro_f1,
        train_rows=len(training_data),
        tuned=tune,
    )


def evaluate_model(
    model: Pipeline,
    frame: pd.DataFrame,
    labels: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Evaluate a fitted model on a labelled frame without touching other splits."""
    evaluation_data = _validate_frame(frame, "evaluation frame")
    label_names = (
        [str(label) for label in labels]
        if labels is not None
        else _model_labels(model)
    )
    predictions = model.predict(evaluation_data["text"])
    return classification_metrics(
        evaluation_data["label"].tolist(),
        [str(label) for label in predictions],
        label_names,
    )


def predict_probabilities(model: Pipeline, text: object) -> dict[str, float]:
    """Return one probability per category for a single resume."""
    cleaned_text = clean_text(text)
    probabilities = model.predict_proba([cleaned_text])[0]
    return {
        label: float(probability)
        for label, probability in zip(_model_labels(model), probabilities, strict=True)
    }


def predict_category(model: Pipeline, text: object) -> tuple[str, float]:
    """Return the most likely category and its confidence."""
    probabilities = predict_probabilities(model, text)
    label, confidence = max(probabilities.items(), key=lambda item: item[1])
    return label, confidence


def save_model(model: Pipeline, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Save a fitted pipeline with compression."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a fitted pipeline."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run `python scripts/train_category_baseline.py` first."
        )
    return joblib.load(path)
