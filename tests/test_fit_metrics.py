"""Tests for the fit-label metrics (accuracy, macro-F1, confusion matrix)."""

import pytest

from resumind.ranking.metrics import bootstrap_macro_f1_difference, fit_metrics


def test_fit_metrics_perfect_predictions():
    labels = ["No Fit", "Potential Fit", "Good Fit", "No Fit"]

    metrics = fit_metrics(labels, labels)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_fit_metrics_hand_checked_example():
    true = ["No Fit", "No Fit", "Potential Fit", "Good Fit"]
    predicted = ["No Fit", "Potential Fit", "Potential Fit", "No Fit"]

    metrics = fit_metrics(true, predicted)

    # F1: No Fit 0.5, Potential Fit 2/3, Good Fit 0, so macro-F1 = (0.5 + 0.6667 + 0) / 3.
    assert metrics["accuracy"] == 0.5
    assert metrics["f1_per_label"] == {"No Fit": 0.5, "Potential Fit": 0.6667, "Good Fit": 0.0}
    assert metrics["macro_f1"] == pytest.approx(0.3889, abs=1e-4)
    # Rows = true label, columns = predicted label.
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_fit_metrics_always_guessing_one_label():
    true = ["No Fit", "No Fit", "Potential Fit", "Good Fit"]

    metrics = fit_metrics(true, ["No Fit"] * 4)

    # Accuracy looks fine, but macro-F1 shows two labels are never found.
    assert metrics["accuracy"] == 0.5
    assert metrics["f1_per_label"]["Potential Fit"] == 0.0
    assert metrics["f1_per_label"]["Good Fit"] == 0.0
    assert metrics["macro_f1"] == pytest.approx(0.2222, abs=1e-4)


# 6 job descriptions, each with one No Fit, one Potential Fit and one Good Fit resume.
BOOTSTRAP_TRUE = ["No Fit", "Potential Fit", "Good Fit"] * 6
BOOTSTRAP_GROUPS = []
for job in range(6):
    BOOTSTRAP_GROUPS.extend([f"job {job}"] * 3)


def test_bootstrap_identical_models_have_no_difference():
    result = bootstrap_macro_f1_difference(
        BOOTSTRAP_TRUE, BOOTSTRAP_TRUE, BOOTSTRAP_TRUE, BOOTSTRAP_GROUPS, n_rounds=50
    )

    assert result["mean_difference"] == 0.0
    assert result["ci_low"] == 0.0
    assert result["ci_high"] == 0.0
    assert result["a_wins_share"] == 0.0
    assert result["groups"] == 6


def test_bootstrap_clearly_better_model_wins_every_round():
    always_no_fit = ["No Fit"] * len(BOOTSTRAP_TRUE)

    result = bootstrap_macro_f1_difference(
        BOOTSTRAP_TRUE, BOOTSTRAP_TRUE, always_no_fit, BOOTSTRAP_GROUPS, n_rounds=50
    )

    # Perfect (macro-F1 1.0) minus always No Fit (F1 0.5 for No Fit only, so 1/6).
    assert result["mean_difference"] == pytest.approx(5 / 6, abs=1e-4)
    assert result["ci_low"] > 0
    assert result["a_wins_share"] == 1.0
