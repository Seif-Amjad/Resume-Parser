"""Tests for the cross-encoder helpers.

Fast tests need no torch or model download. The slow tests load the real
ms-marco MiniLM cross-encoder (about 90 MB the first time).
"""

import numpy as np
import pandas as pd
import pytest

from resumind.ranking.cross_encoder import (
    MAX_LENGTH,
    average_by_row,
    class_weights,
    expand_to_chunks,
    fit_probabilities,
    load_model,
    make_batches,
    mask_resumes,
    mask_text,
    predict_probabilities,
    probabilities_to_labels,
    token_share,
)

RESUME = "Email: jane@mail.com\nGender: Female\nShe built Python APIs with Django."


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------


def test_mask_text_hides_personal_details():
    masked = mask_text(RESUME)

    assert "jane@mail.com" not in masked
    assert "Female" not in masked
    assert "[EMAIL]" in masked
    assert "[GENDER]" in masked
    assert "Python APIs with Django" in masked


def test_mask_resumes_changes_only_the_resume_column():
    df = pd.DataFrame({
        "resume": [RESUME, "Chef, Italian kitchen.", RESUME],
        "job_description": ["Python job", "Chef job", "Django job"],
        "label": ["Good Fit", "No Fit", "Potential Fit"],
        "label_id": [2, 0, 1],
    })

    out = mask_resumes(df)

    assert list(out["job_description"]) == list(df["job_description"])
    assert list(out["label_id"]) == [2, 0, 1]
    assert "jane@mail.com" not in out["resume"].iloc[0]
    assert out["resume"].iloc[0] == out["resume"].iloc[2]
    # The original frame is not changed.
    assert df["resume"].iloc[0] == RESUME


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def test_class_weights_favour_rare_labels():
    # 2 No Fit, 1 Potential Fit, 1 Good Fit: weight = 4 / (3 * count).
    assert class_weights(np.array([0, 0, 1, 2])) == [0.6667, 1.3333, 1.3333]


def test_make_batches_in_order():
    df = pd.DataFrame({"x": range(5)})

    batches = make_batches(df, batch_size=2)

    assert [list(batch) for batch in batches] == [[0, 1], [2, 3], [4]]


def test_make_batches_shuffle_is_repeatable_and_complete():
    df = pd.DataFrame({"x": range(10)})

    first = np.concatenate(make_batches(df, 3, shuffle=True, seed=7))
    second = np.concatenate(make_batches(df, 3, shuffle=True, seed=7))

    assert list(first) == list(second)
    assert sorted(first) == list(range(10))
    assert list(first) != list(range(10))


def test_probabilities_to_labels_picks_the_largest():
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.1, 0.3, 0.6]])

    assert probabilities_to_labels(probabilities) == ["No Fit", "Potential Fit", "Good Fit"]


# ---------------------------------------------------------------------------
# Chunked scoring
# ---------------------------------------------------------------------------


def test_expand_to_chunks_one_row_per_piece():
    df = pd.DataFrame({
        "job_description": ["Python job", "Chef job", "Any job"],
        "resume": ["word " * 300, "short resume", ""],
    })

    pieces = expand_to_chunks(df, words_per_chunk=150)

    assert list(pieces["row_id"]) == [0, 0, 1, 2]
    assert list(pieces["job_description"]) == ["Python job", "Python job", "Chef job", "Any job"]
    assert len(pieces["resume"].iloc[0].split()) == 150
    # An empty resume still gets one (empty) piece, so it gets a score.
    assert pieces["resume"].iloc[3] == ""


def test_average_by_row_averages_each_pairs_pieces():
    probabilities = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    averaged = average_by_row(probabilities, [0, 0, 1], n_rows=2)

    assert averaged.tolist() == [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------
# Real model and tokenizer
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_model_gives_three_probabilities_per_pair():
    tokenizer, model = load_model()
    df = pd.DataFrame({
        "job_description": ["Python developer", "Head chef"],
        "resume": ["Python, Django, PostgreSQL", "Italian kitchen, menu planning"],
    })

    probabilities = predict_probabilities(model, tokenizer, df)

    assert model.config.id2label[2] == "Good Fit"
    assert probabilities.shape == (2, 3)
    assert probabilities.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)


@pytest.mark.slow
def test_fit_probabilities_returns_a_dict_per_resume():
    tokenizer, model = load_model()
    resumes = ["Python, Django, PostgreSQL " * 100, "Italian kitchen, menu planning"]

    for chunked in (False, True):
        results = fit_probabilities("Python developer", resumes, model, tokenizer, chunked=chunked)

        assert len(results) == 2
        for result in results:
            assert list(result) == ["No Fit", "Potential Fit", "Good Fit"]
            assert sum(result.values()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.slow
def test_token_share_splits_long_pairs_fairly():
    tokenizer, _ = load_model()
    long_pair = token_share(tokenizer, ["python " * 1000], ["django " * 1000])
    short_pair = token_share(tokenizer, ["Python developer"], ["Python, Django"])

    # The long pair fills all 509 free tokens (512 minus 3 special tokens),
    # split about evenly between the two sides.
    assert long_pair["pairs_cut"] == 1
    assert long_pair["job_tokens_kept"] + long_pair["resume_tokens_kept"] == MAX_LENGTH - 3
    assert abs(long_pair["job_tokens_kept"] - long_pair["resume_tokens_kept"]) <= 1
    # A short pair is not cut at all.
    assert short_pair["pairs_cut"] == 0
    assert short_pair["job_tokens_kept"] == short_pair["job_tokens_full"]
