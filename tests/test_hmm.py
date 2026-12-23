"""Tests for the HMM NER baseline (resumind/parsing/hmm.py)."""

import itertools

import numpy as np
import pytest

from resumind.parsing.hmm import (
    START,
    is_allowed,
    log_probabilities,
    predict_tags,
    train_hmm,
    word_ids,
    word_shape,
)
from resumind.parsing.ner_data import BIO_LABELS

TOKENS = [
    ["Sara", "Ali", "works", "at", "Acme"],
    ["Omar", "Adel", "works", "at", "Acme"],
    ["Mona", "Samy", "studied", "at", "Cairo", "University"],
]
TAGS = [
    ["B-NAME", "I-NAME", "O", "O", "B-COMPANY"],
    ["B-NAME", "I-NAME", "O", "O", "B-COMPANY"],
    ["B-NAME", "I-NAME", "O", "O", "B-COLLEGE", "I-COLLEGE"],
]


@pytest.mark.parametrize(
    ("word", "shape"),
    [
        ("2021", "<year>"),
        ("12", "<number>"),
        ("B2B", "<has digit>"),
        (",", "<symbol>"),
        ("SQL", "<CAPS>"),
        ("Cairo", "<Capital>"),
        ("A", "<Capital>"),
        ("python", "<lower>"),
    ],
)
def test_word_shape(word, shape):
    assert word_shape(word) == shape


def test_rare_and_new_words_use_their_shape():
    vocabulary = train_hmm(TOKENS, TAGS, min_count=2)["vocabulary"]
    ids = word_ids(["Acme", "Sara", "Zed"], vocabulary)
    assert ids == [vocabulary["Acme"], vocabulary["<Capital>"], vocabulary["<Capital>"]]


def test_log_probabilities_smooth_each_row():
    result = np.exp(log_probabilities(np.array([[3.0, 0.0], [1.0, 1.0]]), smoothing=1.0))
    assert result == pytest.approx(np.array([[0.8, 0.2], [0.5, 0.5]]))


def test_inside_tag_needs_the_same_label_before_it():
    assert is_allowed("B-NAME", "I-NAME")
    assert is_allowed("I-NAME", "I-NAME")
    assert is_allowed("O", "B-NAME")
    assert not is_allowed("O", "I-NAME")
    assert not is_allowed("B-COMPANY", "I-NAME")
    assert not is_allowed("START", "I-NAME")


def test_hmm_tags_names_it_never_saw():
    model = train_hmm(TOKENS, TAGS)
    tags = predict_tags(["Huda", "Nabil", "works", "at", "Acme"], model)
    assert tags == ["B-NAME", "I-NAME", "O", "O", "B-COMPANY"]


def path_score(tag_ids, ids, model):
    """Log probability of one tag sequence, added up step by step."""
    total = 0.0
    previous = START
    for tag_id, word_id in zip(tag_ids, ids):
        total += model["transition"][previous, tag_id] + model["emission"][tag_id, word_id]
        previous = tag_id
    return total


def test_viterbi_finds_the_best_of_all_possible_paths():
    model = train_hmm(TOKENS, TAGS)
    tokens = ["Sara", "at", "University"]
    ids = word_ids(tokens, model["vocabulary"])

    best_score = -np.inf
    for tag_ids in itertools.product(range(len(BIO_LABELS)), repeat=len(tokens)):
        best_score = max(best_score, path_score(tag_ids, ids, model))

    predicted = [BIO_LABELS.index(tag) for tag in predict_tags(tokens, model)]
    assert path_score(predicted, ids, model) == pytest.approx(best_score)


def test_empty_resume_has_no_tags():
    assert predict_tags([], train_hmm(TOKENS, TAGS)) == []
