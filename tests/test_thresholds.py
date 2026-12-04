"""Tests for turning similarity scores into fit labels."""

from resumind.ranking.thresholds import candidate_cutoffs, scores_to_labels, tune_thresholds


def test_scores_to_labels_at_the_boundaries():
    labels = scores_to_labels([0.29, 0.3, 0.59, 0.6, 0.9], low=0.3, high=0.6)

    assert labels == ["No Fit", "Potential Fit", "Potential Fit", "Good Fit", "Good Fit"]


def test_candidate_cutoffs_are_sorted_without_repeats():
    assert candidate_cutoffs([0.5, 0.5, 0.5]) == [0.5]

    cutoffs = candidate_cutoffs([0.1, 0.4, 0.9])
    assert cutoffs == sorted(cutoffs)
    assert len(cutoffs) == len(set(cutoffs))
    assert len(cutoffs) == 49  # 2nd, 4th, ... 98th percentile
    assert len(candidate_cutoffs([0.1, 0.4, 0.9], step=10)) == 9


def test_tune_thresholds_finds_a_perfect_split():
    scores = [0.10, 0.15, 0.20, 0.45, 0.50, 0.55, 0.80, 0.85, 0.90]
    labels = ["No Fit"] * 3 + ["Potential Fit"] * 3 + ["Good Fit"] * 3

    # step=10 tries only 9 cut-offs, which keeps the test fast.
    low, high, macro_f1 = tune_thresholds(scores, labels, step=10)

    assert macro_f1 == 1.0
    assert low < high
    assert scores_to_labels(scores, low, high) == labels


def test_tune_thresholds_does_its_best_on_mixed_data():
    # One Potential Fit sits among the Good Fits, so a perfect split is impossible.
    scores = [0.1, 0.2, 0.5, 0.6, 0.8, 0.85, 0.9]
    labels = ["No Fit", "No Fit", "Potential Fit", "Potential Fit", "Good Fit", "Potential Fit", "Good Fit"]

    low, high, macro_f1 = tune_thresholds(scores, labels, step=10)

    assert 0.5 < macro_f1 < 1.0
    assert scores_to_labels([0.1, 0.2], low, high) == ["No Fit", "No Fit"]
