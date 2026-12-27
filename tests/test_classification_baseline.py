"""Tests for the TF-IDF + Logistic Regression category baseline."""

from __future__ import annotations

import pandas as pd
import pytest

from resumind.classification.baseline import (
    evaluate_model,
    load_model,
    predict_category,
    predict_probabilities,
    save_model,
    train_baseline,
)
from resumind.classification.metrics import classification_metrics

CATEGORY_WORDS = {
    "ENGINEERING": ("python", "database", "api"),
    "HR": ("recruiting", "onboarding", "employee"),
    "SALES": ("quota", "pipeline", "client"),
}


def make_frame(rows_per_label: int = 12) -> pd.DataFrame:
    rows = []
    for label, words in CATEGORY_WORDS.items():
        for index in range(rows_per_label):
            text = " ".join(words[(index + offset) % len(words)] for offset in range(3))
            rows.append({"id": f"{label}-{index}", "text": text, "label": label})
    return pd.DataFrame(rows)


def train_fast_model(frame: pd.DataFrame):
    return train_baseline(
        frame,
        tune=False,
        max_features=1_000,
        min_df=1,
        ngram_range=(1, 1),
    )


def test_train_baseline_learns_simple_categories():
    frame = make_frame()

    result = train_fast_model(frame)
    metrics = evaluate_model(result.model, frame, labels=result.labels)

    assert result.train_rows == len(frame)
    assert result.tuned is False
    assert result.labels == ["ENGINEERING", "HR", "SALES"]
    assert metrics["accuracy"] >= 0.95
    assert metrics["macro_f1"] >= 0.95


def test_train_baseline_can_tune_on_training_data():
    frame = make_frame(rows_per_label=6)

    result = train_baseline(
        frame,
        tune=True,
        max_features=1_000,
        min_df=1,
        ngram_range=(1, 1),
        c_values=(1.0,),
        class_weights=(None,),
        cv_folds=2,
    )

    assert result.tuned is True
    assert result.cv_macro_f1 is not None
    assert result.best_params["clf__C"] == 1.0
    assert result.best_params["clf__class_weight"] is None


def test_save_and_load_model_round_trip(tmp_path):
    frame = make_frame()
    result = train_fast_model(frame)
    path = save_model(result.model, tmp_path / "model.joblib")

    loaded = load_model(path)
    original = evaluate_model(result.model, frame)
    restored = evaluate_model(loaded, frame)

    assert path.exists()
    assert restored["accuracy"] == original["accuracy"]
    assert restored["confusion_matrix"] == original["confusion_matrix"]


def test_prediction_returns_label_and_confidence():
    frame = make_frame()
    result = train_fast_model(frame)

    probabilities = predict_probabilities(result.model, "python api database")
    label, confidence = predict_category(result.model, "python api database")

    assert set(probabilities) == set(result.labels)
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert label in result.labels
    assert 0.0 <= confidence <= 1.0
    assert confidence == pytest.approx(max(probabilities.values()))


def test_empty_text_does_not_crash():
    frame = make_frame()
    result = train_fast_model(frame)

    label, confidence = predict_category(result.model, "")

    assert label in result.labels
    assert 0.0 <= confidence <= 1.0


def test_metrics_include_per_class_scores_and_confusions():
    metrics = classification_metrics(
        ["HR", "SALES", "HR"],
        ["HR", "SALES", "SALES"],
        ["ENGINEERING", "HR", "SALES"],
    )

    assert metrics["rows"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert "macro_precision" in metrics
    assert "macro_recall" in metrics
    assert "weighted_precision" in metrics
    assert "weighted_recall" in metrics
    assert 0.0 <= metrics["macro_precision"] <= 1.0
    assert 0.0 <= metrics["macro_recall"] <= 1.0
    assert set(metrics["per_class"]) == {"ENGINEERING", "HR", "SALES"}
    assert metrics["per_class"]["HR"]["support"] == 2
    assert len(metrics["confusion_matrix"]["matrix"]) == 3
    assert metrics["top_confusions"][0] == {
        "true": "HR",
        "predicted": "SALES",
        "count": 1,
    }
