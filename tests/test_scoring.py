"""Tests for the scoring formula, weight learning and top-K."""

import numpy as np
import pytest

from resumind.ranking.scoring import (
    HAND_WEIGHTS,
    combine,
    fill_unknown,
    fit_score,
    learn_weights,
    normalise_weights,
    rank,
    top_k,
)


def test_fit_score_counts_potential_as_half():
    probabilities = {"No Fit": 0.2, "Potential Fit": 0.4, "Good Fit": 0.4}

    assert fit_score(probabilities) == pytest.approx(0.6)


def test_combine_all_scores_known():
    scores = {"semantic": 0.5, "fit": 1.0, "skills": 0.0, "experience": 0.8}

    # 0.3 * 0.5 + 0.5 * 1.0 + 0.2 * 0.0 (experience has weight 0).
    assert combine(scores, HAND_WEIGHTS) == pytest.approx(0.65)


def test_combine_shares_out_an_unknown_score():
    scores = {"semantic": 0.5, "fit": 1.0, "skills": None, "experience": None}

    # Skills is unknown, so its 0.2 is shared out: (0.15 + 0.5) / 0.8.
    assert combine(scores, HAND_WEIGHTS) == pytest.approx(0.8125)


def test_combine_nothing_known_gives_zero():
    assert combine({"skills": None}, HAND_WEIGHTS) == 0.0


def test_normalise_weights_clips_negatives_and_sums_to_one():
    weights = normalise_weights({"semantic": 2.0, "fit": -1.0, "skills": 1.0, "experience": 1.0})

    assert weights == {"semantic": 0.5, "fit": 0.0, "skills": 0.25, "experience": 0.25}


def test_normalise_weights_all_negative_gives_equal_weights():
    weights = normalise_weights({"semantic": -1.0, "fit": -2.0, "skills": 0.0, "experience": -0.5})

    assert list(weights.values()) == [0.25, 0.25, 0.25, 0.25]


def test_fill_unknown_uses_the_column_average():
    rows = [
        {"semantic": 0.2, "fit": 0.4, "skills": None, "experience": None},
        {"semantic": 0.4, "fit": 0.6, "skills": 0.5, "experience": None},
    ]

    matrix = fill_unknown(rows)

    # Skills: the one known value (0.5). Experience: never known, so 0.
    assert matrix.tolist() == [[0.2, 0.4, 0.5, 0.0], [0.4, 0.6, 0.5, 0.0]]


def test_learn_weights_finds_the_useful_score():
    rng = np.random.default_rng(0)
    rows = []
    labels = []
    for _ in range(300):
        fit = float(rng.random())
        rows.append({"semantic": float(rng.random()), "fit": fit, "skills": float(rng.random()), "experience": None})
        # Only fit decides the label here.
        labels.append("Good Fit" if fit > 0.6 else "No Fit")

    weights, coefficients = learn_weights(rows, labels)

    assert weights["fit"] > 0.5
    assert coefficients["fit"] > coefficients["semantic"]
    for value in weights.values():
        assert value >= 0
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)


def test_rank_breaks_ties_by_resume_id():
    pairs = rank(["b", "a", "c"], [0.5, 0.5, 0.9])

    assert pairs == [("c", 0.9), ("a", 0.5), ("b", 0.5)]


def test_top_k_keeps_the_best_k():
    assert top_k(["b", "a", "c"], [0.5, 0.5, 0.9], 2) == [("c", 0.9), ("a", 0.5)]
