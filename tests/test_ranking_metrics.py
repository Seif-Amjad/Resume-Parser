"""Tests for the ranking metrics (P@K, MRR, NDCG@K) and their bootstrap."""

import pytest

from resumind.ranking.metrics import (
    bootstrap_mean_difference,
    ndcg_at_k,
    precision_at_k,
    ranked_labels_by_job,
    ranking_metrics,
    reciprocal_rank,
)


def test_precision_at_k():
    relevant = [1, 0, 1, 0, 0, 1]

    assert precision_at_k(relevant, 5) == 0.4
    assert precision_at_k(relevant, 1) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank([0, 0, 1, 1]) == pytest.approx(1 / 3)
    assert reciprocal_rank([1, 0]) == 1.0
    assert reciprocal_rank([0, 0]) == 0.0


def test_ndcg_hand_checked():
    # DCG = 2/log2(2) + 0 + 1/log2(4) = 2.5; best order [2, 1, 0] gives 2 + 1/log2(3).
    assert ndcg_at_k([2, 0, 1], 3) == pytest.approx(0.9502, abs=1e-4)
    assert ndcg_at_k([2, 1, 0], 3) == 1.0


def test_ndcg_is_none_when_nothing_is_relevant():
    assert ndcg_at_k([0, 0, 0], 3) is None


def test_ranked_labels_by_job_sorts_and_breaks_ties_by_row():
    job_ids = [0, 0, 0, 1]
    labels = ["No Fit", "Good Fit", "Potential Fit", "No Fit"]
    scores = [0.5, 0.9, 0.5, 0.1]

    ranked = ranked_labels_by_job(job_ids, labels, scores)

    # Rows 0 and 2 tie at 0.5, so row 0 comes first.
    assert ranked == {0: ["Good Fit", "No Fit", "Potential Fit"], 1: ["No Fit"]}


def test_ranking_metrics_strict_lenient_and_skipped():
    job_ids = [0, 0, 0, 1, 1]
    labels = ["No Fit", "Good Fit", "Potential Fit", "Potential Fit", "No Fit"]
    scores = [0.9, 0.8, 0.1, 0.2, 0.7]

    result = ranking_metrics(job_ids, labels, scores)

    # Job 0 ranks No, Good, Potential. Job 1 ranks No, Potential and has no Good Fit.
    assert result["jobs"] == 2
    assert result["metrics"]["MRR"] == 0.5
    assert result["metrics"]["P@5"] == 0.2
    assert result["skipped"]["MRR"] == 1
    # Lenient: Potential counts too, so job 1 is kept.
    assert result["metrics"]["MRR (lenient)"] == 0.5
    assert result["metrics"]["P@5 (lenient)"] == pytest.approx(0.3)
    assert result["skipped"]["MRR (lenient)"] == 0
    # NDCG@5: job 0 = (2/log2(3) + 1/2) / (2 + 1/log2(3)), job 1 = (1/log2(3)) / 1.
    assert result["metrics"]["NDCG@5"] == pytest.approx((0.6697 + 0.6309) / 2, abs=1e-4)


def test_bootstrap_identical_scorers_have_no_difference():
    values = [0.2, 0.5, 0.9, 0.4]

    result = bootstrap_mean_difference(values, values, n_rounds=50)

    assert result["mean_difference"] == 0.0
    assert result["a_wins_share"] == 0.0


def test_bootstrap_always_better_scorer_wins():
    a = [0.3, 0.6, 1.0, 0.5]
    b = [0.2, 0.5, 0.9, 0.4]

    result = bootstrap_mean_difference(a, b, n_rounds=50)

    assert result["mean_difference"] == pytest.approx(0.1)
    assert result["ci_low"] > 0
    assert result["a_wins_share"] == 1.0
