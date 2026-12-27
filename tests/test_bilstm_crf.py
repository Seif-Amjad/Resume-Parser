"""Tests for the BiLSTM-CRF tagger.

Fast tests need no torch. The slow tests build small untrained models, so
they need torch but no trained model and no download.
"""

import itertools

import pytest

from resumind.parsing.bilstm_vocab import (
    MAX_WORD_LENGTH,
    UNKNOWN_ID,
    blocked_starts,
    blocked_transitions,
    build_characters,
    build_vocabulary,
    can_follow,
    character_ids,
    line_starts,
    word_ids,
)
from resumind.parsing.ner_data import BIO_LABELS, tokenize_with_spans

TOKENS = [
    ["Sara", "Ali", "works", "at", "Acme"],
    ["Omar", "Adel", "works", "at", "Acme"],
]
TAGS = [
    ["B-NAME", "I-NAME", "O", "O", "B-COMPANY"],
    ["B-NAME", "I-NAME", "O", "O", "B-COMPANY"],
]


def test_rare_and_new_words_are_unknown():
    vocabulary = build_vocabulary(TOKENS, min_count=2)

    ids = word_ids(["Acme", "Sara", "Zed"], vocabulary)

    assert ids == [vocabulary["Acme"], UNKNOWN_ID, UNKNOWN_ID]


def test_character_ids_cut_long_words_and_mark_new_characters():
    characters = build_characters(TOKENS)

    assert character_ids("Ali", characters) == [characters["A"], characters["l"], characters["i"]]
    assert character_ids("7", characters) == [UNKNOWN_ID]
    assert len(character_ids("a" * 50, characters)) == MAX_WORD_LENGTH


def test_line_starts_marks_the_first_token_of_each_line():
    text = "Sara Ali\nEngineer at Acme\n\nCairo"
    token_spans = [(start, end) for _, start, end in tokenize_with_spans(text)]

    assert line_starts(text, token_spans) == [1, 0, 1, 0, 0, 1]


def test_inside_tag_needs_the_same_label_before_it():
    assert can_follow("B-NAME", "I-NAME")
    assert can_follow("I-NAME", "I-NAME")
    assert can_follow("O", "B-NAME")
    assert not can_follow("O", "I-NAME")
    assert not can_follow("B-COMPANY", "I-NAME")
    assert not can_follow(None, "I-NAME")


def test_blocked_tables_follow_the_label_order():
    inside_name = BIO_LABELS.index("I-NAME")

    assert blocked_starts()[inside_name]
    assert blocked_transitions()[BIO_LABELS.index("O")][inside_name]
    assert not blocked_transitions()[BIO_LABELS.index("B-NAME")][inside_name]


def make_model(seed=0):
    """A small untrained tagger with random CRF scores and no dropout."""
    import torch

    from resumind.parsing.bilstm_crf import BiLstmCrf

    torch.manual_seed(seed)
    vocabulary = build_vocabulary(TOKENS, min_count=1)
    model = BiLstmCrf(vocabulary, build_characters(TOKENS), hidden_size=8, dropout=0.0)
    torch.nn.init.normal_(model.transitions)
    torch.nn.init.normal_(model.starts)
    return model


def path_score(path, scores, transitions, starts):
    """Score of one tag sequence, added up step by step."""
    total = starts[path[0]] + scores[0][path[0]]
    for index in range(1, len(path)):
        total += transitions[path[index - 1]][path[index]] + scores[index][path[index]]
    return total


@pytest.mark.slow
def test_crf_matches_a_check_of_every_possible_path():
    import torch

    model = make_model()
    tokens = ["Sara", "Ali", "works"]
    gold = [BIO_LABELS.index(tag) for tag in ("B-NAME", "I-NAME", "O")]
    with torch.no_grad():
        scores = model(tokens, [1, 0, 0]).double()
        loss = model.loss(scores, torch.tensor(gold)).item()
        predicted = model.best_path(scores)
        transitions, starts = model.crf_scores()

    tables = (scores.tolist(), transitions.tolist(), starts.tolist())
    all_scores = {}
    for path in itertools.product(range(len(BIO_LABELS)), repeat=len(tokens)):
        all_scores[path] = path_score(path, *tables)
    log_total = torch.logsumexp(torch.tensor(list(all_scores.values())).double(), dim=0).item()

    assert tuple(predicted) == max(all_scores, key=all_scores.get)
    assert loss == pytest.approx((log_total - all_scores[tuple(gold)]) / len(tokens), abs=1e-4)


@pytest.mark.slow
def test_untrained_model_still_gives_valid_bio_tags():
    from resumind.parsing.bilstm_crf import predict_tags

    tokens = ["Mona", "works", "at", "Cairo", "University", "since", "2021"] * 20
    for seed in range(5):
        tags = predict_tags(make_model(seed), tokens, [0] * len(tokens))

        assert len(tags) == len(tokens)
        previous = None
        for tag in tags:
            assert can_follow(previous, tag)
            previous = tag


@pytest.mark.slow
def test_model_learns_two_short_resumes_and_survives_saving(tmp_path):
    import torch

    from resumind.parsing.bilstm_crf import load_model, predict_entities, predict_tags, save_model

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(60):
        for tokens, tags in zip(TOKENS, TAGS):
            tag_ids = torch.tensor([BIO_LABELS.index(tag) for tag in tags])
            loss = model.loss(model(tokens, [1, 0, 0, 0, 0]), tag_ids)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    save_model(model, tmp_path / "model.pt")
    loaded = load_model(tmp_path / "model.pt")

    for tokens, tags in zip(TOKENS, TAGS):
        assert predict_tags(loaded, tokens, [1, 0, 0, 0, 0]) == tags
    entities = predict_entities("Sara Ali works at Acme", loaded)
    assert [(entity.text, entity.label) for entity in entities] == [
        ("Sara Ali", "NAME"),
        ("Acme", "COMPANY"),
    ]


@pytest.mark.slow
def test_empty_resume_has_no_tags():
    from resumind.parsing.bilstm_crf import predict_entities

    assert predict_entities("", make_model()) == []
