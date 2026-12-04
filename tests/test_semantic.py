"""Tests for the Sentence-BERT similarity module.

The fast tests use FakeModel instead of a real model, so CI needs no
download and no torch. The slow test uses the real MiniLM model.
"""

import numpy as np
import pytest

from resumind.ranking.semantic import (
    WORDS_PER_CHUNK,
    embed_text,
    load_model,
    normalise,
    semantic_scores,
    split_into_chunks,
)

# Each chunk gets the vector of its first word (all already length 1).
FAKE_VECTORS = {
    "python": [1.0, 0.0, 0.0],
    "chef": [0.0, 1.0, 0.0],
    "java": [0.6, 0.8, 0.0],
    "opposite": [-1.0, 0.0, 0.0],
}


class FakeModel:
    """Stands in for a Sentence-BERT model and remembers what it was asked to encode."""

    def __init__(self):
        self.encoded = []

    def encode(self, chunks, normalize_embeddings=False):
        self.encoded.append(chunks)
        vectors = []
        for chunk in chunks:
            vectors.append(FAKE_VECTORS[chunk.split()[0]])
        return np.array(vectors)


def words(first_word, count):
    """A text of count words that starts with first_word."""
    return first_word + " filler" * (count - 1)


# ---------------------------------------------------------------------------
# Chunking and vectors
# ---------------------------------------------------------------------------


def test_split_into_chunks_counts_words():
    chunks = split_into_chunks(words("python", 2 * WORDS_PER_CHUNK + 50))

    assert len(chunks) == 3
    assert len(chunks[0].split()) == WORDS_PER_CHUNK
    assert len(chunks[1].split()) == WORDS_PER_CHUNK
    assert len(chunks[2].split()) == 50


def test_split_into_chunks_ignores_extra_whitespace():
    assert split_into_chunks("a  b\n\nc", words_per_chunk=2) == ["a b", "c"]


def test_split_into_chunks_empty_text():
    assert split_into_chunks("   \n") == []


def test_normalise_gives_length_one():
    assert normalise(np.array([3.0, 4.0])) == pytest.approx([0.6, 0.8])


def test_normalise_keeps_zero_vector():
    assert normalise(np.array([0.0, 0.0])) == pytest.approx([0.0, 0.0])


def test_embed_text_averages_the_chunks():
    model = FakeModel()
    text = words("python", WORDS_PER_CHUNK) + " " + words("chef", WORDS_PER_CHUNK)

    vector = embed_text(text, model)

    # Average of [1, 0, 0] and [0, 1, 0], scaled back to length 1.
    assert vector == pytest.approx([0.7071, 0.7071, 0.0], abs=1e-4)
    assert len(model.encoded[0]) == 2


def test_embed_text_empty_text_is_none():
    assert embed_text("", FakeModel()) is None


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def test_semantic_scores_keeps_resume_order():
    resumes = ["python developer", "chef cook", "java developer"]

    scores = semantic_scores("python job", resumes, model=FakeModel())

    assert scores == pytest.approx([1.0, 0.0, 0.6])


def test_semantic_scores_long_resume_counts_later_chunks():
    # Python only appears after the first chunk; truncating would miss it.
    resume = words("chef", WORDS_PER_CHUNK) + " " + words("python", WORDS_PER_CHUNK)

    scores = semantic_scores("python job", [resume], model=FakeModel())

    assert scores == pytest.approx([0.7071], abs=1e-4)


def test_semantic_scores_negative_becomes_zero():
    scores = semantic_scores("python job", ["opposite text"], model=FakeModel())

    assert scores == [0.0]


def test_semantic_scores_empty_texts_score_zero():
    model = FakeModel()

    assert semantic_scores("python job", ["", "python dev"], model=model) == pytest.approx([0.0, 1.0])
    assert semantic_scores("", ["python dev"], model=model) == [0.0]


# ---------------------------------------------------------------------------
# Real model (downloads about 90 MB the first time)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_model_prefers_the_matching_resume():
    job = "We need a Python developer to build REST APIs with Django and PostgreSQL."
    resumes = [
        "Head chef with 8 years in Italian restaurants, menu planning and kitchen staff training.",
        "Backend engineer: Python, Django REST framework, PostgreSQL, Docker, unit testing.",
    ]

    scores = semantic_scores(job, resumes)

    assert scores[1] > scores[0]
    assert load_model() is load_model()
