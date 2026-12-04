"""Tests for the fit-label metrics (accuracy, macro-F1, confusion matrix)."""

import pytest

from resumind.ranking.metrics import fit_metrics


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
