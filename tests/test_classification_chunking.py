"""Fast tests for resume chunking and prediction aggregation."""

from __future__ import annotations

import math

import pytest

from resumind.classification.chunking import (
    aggregate_chunk_probabilities,
    build_chunk_input_ids,
    compute_class_weights,
    token_windows,
    top_label,
    validate_chunking,
)


def test_token_windows_keeps_overlap_and_covers_the_tail():
    assert token_windows(list(range(8)), window_size=4, stride=2) == [
        [0, 1, 2, 3],
        [2, 3, 4, 5],
        [4, 5, 6, 7],
    ]


def test_token_windows_returns_one_empty_window_for_empty_input():
    assert token_windows([], window_size=4, stride=2) == [[]]


def test_token_windows_returns_short_input_unchanged():
    assert token_windows([1, 2], window_size=4, stride=2) == [[1, 2]]


@pytest.mark.parametrize(
    ("window_size", "stride"),
    [(0, 0), (4, -1), (4, 4), (4, 5)],
)
def test_token_windows_rejects_invalid_parameters(window_size, stride):
    with pytest.raises(ValueError):
        token_windows([1, 2, 3], window_size=window_size, stride=stride)


def test_validate_chunking_accounts_for_special_tokens():
    validate_chunking(max_length=6, stride=3)

    with pytest.raises(ValueError, match="content window"):
        validate_chunking(max_length=6, stride=4)

    with pytest.raises(ValueError, match="max_length"):
        validate_chunking(max_length=3, stride=1)


def test_build_chunk_input_ids_adds_special_tokens_and_padding():
    chunks = build_chunk_input_ids(
        [10, 11],
        cls_token_id=101,
        sep_token_id=102,
        pad_token_id=0,
        max_length=6,
        stride=2,
    )

    assert chunks == [
        {
            "input_ids": [101, 10, 11, 102, 0, 0],
            "attention_mask": [1, 1, 1, 1, 0, 0],
        }
    ]


def test_build_chunk_input_ids_creates_overlapping_windows():
    chunks = build_chunk_input_ids(
        [10, 11, 12, 13, 14, 15],
        cls_token_id=101,
        sep_token_id=102,
        pad_token_id=0,
        max_length=6,
        stride=2,
    )

    assert [chunk["input_ids"] for chunk in chunks] == [
        [101, 10, 11, 12, 13, 102],
        [101, 12, 13, 14, 15, 102],
    ]
    assert all(sum(chunk["attention_mask"]) == 6 for chunk in chunks)


def test_build_chunk_input_ids_handles_empty_text():
    chunks = build_chunk_input_ids(
        [],
        cls_token_id=101,
        sep_token_id=102,
        pad_token_id=0,
        max_length=6,
        stride=2,
    )

    assert chunks == [
        {
            "input_ids": [101, 102, 0, 0, 0, 0],
            "attention_mask": [1, 1, 0, 0, 0, 0],
        }
    ]


def test_aggregate_chunk_probabilities_averages_rows():
    averaged = aggregate_chunk_probabilities([[0.2, 0.8], [0.4, 0.6]])

    assert averaged == pytest.approx([0.3, 0.7])


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[]],
        [[0.5, 0.5], [1.0]],
        [[0.5, -0.1]],
        [[0.5, math.nan]],
    ],
)
def test_aggregate_chunk_probabilities_rejects_bad_input(rows):
    with pytest.raises(ValueError):
        aggregate_chunk_probabilities(rows)


def test_top_label_returns_the_highest_probability():
    assert top_label([0.1, 0.7, 0.2], ["HR", "SALES", "ENGINEERING"]) == (
        "SALES",
        0.7,
    )


def test_top_label_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        top_label([0.5, 0.5], ["HR"])


def test_compute_class_weights_prioritises_rare_labels():
    weights = compute_class_weights(
        ["A", "A", "A", "A", "B", "B", "C"],
        ["A", "B", "C"],
    )

    assert weights[0] < weights[1] < weights[2]
    assert weights[0] == pytest.approx(7 / (3 * 4))
    assert weights[1] == pytest.approx(7 / (3 * 2))
    assert weights[2] == pytest.approx(7 / (3 * 1))


@pytest.mark.parametrize(
    ("labels", "order"),
    [
        (["A"], ["A", "B"]),
        (["A", "B"], ["A", "A"]),
        (["A", "B"], []),
    ],
)
def test_compute_class_weights_rejects_bad_labels(labels, order):
    with pytest.raises(ValueError):
        compute_class_weights(labels, order)
