"""Helpers for chunking long resumes and combining chunk predictions."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

DEFAULT_MAX_LENGTH = 512
DEFAULT_STRIDE = 128


def validate_chunking(max_length: int, stride: int) -> None:
    """Raise if the chunk length or overlap cannot produce progress."""
    if max_length < 4:
        raise ValueError(f"max_length must be at least 4, got {max_length}")
    if stride < 0:
        raise ValueError(f"stride must not be negative, got {stride}")

    window_size = max_length - 2
    if stride >= window_size:
        raise ValueError(
            f"stride ({stride}) must be smaller than the content window ({window_size})"
        )


def token_windows(
    token_ids: Sequence[int],
    window_size: int,
    stride: int,
) -> list[list[int]]:
    """Split token IDs into overlapping windows, including one window for empty input."""
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1, got {window_size}")
    if stride < 0:
        raise ValueError(f"stride must not be negative, got {stride}")
    if stride >= window_size:
        raise ValueError(
            f"stride ({stride}) must be smaller than window_size ({window_size})"
        )

    ids = [int(token_id) for token_id in token_ids]
    if not ids:
        return [[]]

    windows: list[list[int]] = []
    start = 0
    while start < len(ids):
        end = start + window_size
        windows.append(ids[start:end])
        if end >= len(ids):
            break
        start += window_size - stride
    return windows


def build_chunk_input_ids(
    token_ids: Sequence[int],
    *,
    cls_token_id: int,
    sep_token_id: int,
    pad_token_id: int = 0,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
) -> list[dict[str, list[int]]]:
    """Add special tokens, pad each window, and return model-ready lists."""
    validate_chunking(max_length, stride)
    window_size = max_length - 2
    chunks: list[dict[str, list[int]]] = []

    for window in token_windows(token_ids, window_size, stride):
        input_ids = [int(cls_token_id), *window, int(sep_token_id)]
        attention_mask = [1] * len(input_ids)
        padding = max_length - len(input_ids)
        input_ids.extend([int(pad_token_id)] * padding)
        attention_mask.extend([0] * padding)
        chunks.append({"input_ids": input_ids, "attention_mask": attention_mask})
    return chunks


def aggregate_chunk_probabilities(
    chunk_probabilities: Sequence[Sequence[float]],
) -> list[float]:
    """Average one probability vector per chunk into one vector per resume."""
    if not chunk_probabilities:
        raise ValueError("At least one chunk probability vector is required")

    width = len(chunk_probabilities[0])
    if width == 0:
        raise ValueError("Chunk probability vectors must not be empty")

    totals = [0.0] * width
    for row in chunk_probabilities:
        if len(row) != width:
            raise ValueError("All chunk probability vectors must have the same length")
        for index, value in enumerate(row):
            probability = float(value)
            if not math.isfinite(probability) or probability < 0.0:
                raise ValueError("Probabilities must be finite and non-negative")
            totals[index] += probability

    count = len(chunk_probabilities)
    return [total / count for total in totals]


def top_label(
    probabilities: Sequence[float],
    labels: Sequence[str],
) -> tuple[str, float]:
    """Return the highest-probability label and its score."""
    if not labels:
        raise ValueError("labels must not be empty")
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")

    best_index = max(range(len(labels)), key=lambda index: float(probabilities[index]))
    return str(labels[best_index]), float(probabilities[best_index])


def compute_class_weights(
    labels: Sequence[str],
    label_order: Sequence[str],
) -> list[float]:
    """Return inverse-frequency class weights in ``label_order``."""
    order = [str(label) for label in label_order]
    if not order:
        raise ValueError("label_order must not be empty")
    if len(set(order)) != len(order):
        raise ValueError("label_order must not contain duplicates")

    counts = Counter(str(label) for label in labels)
    missing = [label for label in order if counts[label] == 0]
    if missing:
        raise ValueError(f"No training rows for labels: {missing}")

    total = sum(counts[label] for label in order)
    class_count = len(order)
    return [total / (class_count * counts[label]) for label in order]
