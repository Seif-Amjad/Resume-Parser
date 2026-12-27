"""Tests for the BiGRU classifier helpers and PyTorch model.

Fast tests cover ``rnn_data.py`` with zero torch imports (safe for CI).
Slow tests exercise the PyTorch BiGRU network, training, and round-trip I/O.
"""

from __future__ import annotations

import pandas as pd
import pytest

from resumind.classification.rnn_data import (
    PAD_ID,
    PAD_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    build_vocab,
    encode_text,
    load_vocab,
    pad_sequences,
    save_vocab,
    tokenize_words,
)


def test_tokenize_words_keeps_tech_symbols_and_strips_html():
    tokens = tokenize_words("<p>C++, C#, Node.js, and Python.</p>")
    assert tokens == ["c++", "c#", "node.js", "and", "python"]


def test_build_vocab_reserves_special_tokens_and_filters_rare_words():
    vocab = build_vocab(["python python sql", "python java"], max_vocab=10, min_freq=2)

    assert vocab[PAD_TOKEN] == PAD_ID
    assert vocab[UNK_TOKEN] == UNK_ID
    assert "python" in vocab
    assert "sql" not in vocab
    assert "java" not in vocab


def test_build_vocab_respects_max_vocab_deterministically():
    first = build_vocab(["alpha beta gamma delta"] * 2, max_vocab=4, min_freq=1)
    second = build_vocab(["alpha beta gamma delta"] * 2, max_vocab=4, min_freq=1)

    assert len(first) == 4
    assert first == second
    assert set(first) == {PAD_TOKEN, UNK_TOKEN, "alpha", "beta"}


def test_encode_text_handles_empty_oov_and_truncation():
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, "python": 2, "sql": 3}

    assert encode_text("", vocab) == [UNK_ID]
    assert encode_text("unknown python sql", vocab, max_tokens=2) == [UNK_ID, 2]


def test_pad_sequences_right_pads_and_tracks_lengths():
    padded, lengths = pad_sequences([[2, 3, 4], [5]])

    assert padded == [[2, 3, 4], [5, PAD_ID, PAD_ID]]
    assert lengths == [3, 1]


def test_pad_sequences_rejects_empty_sequence():
    with pytest.raises(ValueError, match="at least one token"):
        pad_sequences([[1], []])


def test_vocab_save_and_load_round_trip(tmp_path):
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, "python": 2}
    path = save_vocab(vocab, tmp_path / "vocab.json")

    assert load_vocab(path) == vocab


# ---------------------------------------------------------------------------
# Slow: PyTorch BiGRU tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bigru_trains_and_round_trips(tmp_path):
    from resumind.classification.rnn import (
        load_model,
        predict_category,
        predict_probabilities,
        save_model,
        train_bigru,
    )

    rows = []
    specs = {
        "ENGINEERING": "python django api docker kubernetes postgres",
        "HR": "recruiting onboarding interviews payroll talent employee",
        "SALES": "quota revenue pipeline closing clients prospecting",
    }
    for label, text in specs.items():
        for i in range(12):
            rows.append({"text": f"{text} project {i}", "label": label})
    df = pd.DataFrame(rows)
    labels = sorted(specs)

    result = train_bigru(
        df,
        df,
        labels,
        max_vocab=200,
        min_freq=1,
        max_tokens=32,
        embed_dim=16,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
        epochs=15,
        batch_size=6,
        learning_rate=1e-2,
        patience=5,
        device="cpu",
    )
    assert result.best_validation.metrics["accuracy"] >= 0.9

    model_dir = save_model(
        result.model,
        result.vocab,
        result.labels,
        max_tokens=result.max_tokens,
        path=tmp_path / "bigru",
    )
    loaded_model, loaded_vocab, loaded_labels, max_tokens = load_model(model_dir)
    probs = predict_probabilities(
        loaded_model,
        loaded_vocab,
        "python docker kubernetes",
        loaded_labels,
        max_tokens=max_tokens,
        device="cpu",
    )
    label, conf = predict_category(
        loaded_model,
        loaded_vocab,
        "python docker kubernetes",
        loaded_labels,
        max_tokens=max_tokens,
        device="cpu",
    )

    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert label == "ENGINEERING"
    assert conf == pytest.approx(max(probs.values()))


@pytest.mark.slow
def test_plain_rnn_trains_and_round_trips(tmp_path):
    from resumind.classification.rnn import (
        load_model,
        predict_category,
        save_model,
        train_bigru,
    )

    rows = []
    specs = {
        "ENGINEERING": "python django api docker kubernetes postgres",
        "HR": "recruiting onboarding interviews payroll talent employee",
        "SALES": "quota revenue pipeline closing clients prospecting",
    }
    for label, text in specs.items():
        for i in range(12):
            rows.append({"text": f"{text} project {i}", "label": label})
    df = pd.DataFrame(rows)

    result = train_bigru(
        df,
        df,
        sorted(specs),
        max_vocab=200,
        min_freq=1,
        max_tokens=32,
        embed_dim=16,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
        cell_type="rnn",
        bidirectional=False,
        epochs=15,
        batch_size=6,
        learning_rate=5e-3,
        patience=5,
        device="cpu",
    )
    assert result.model.config["cell_type"] == "rnn"
    assert result.model.config["bidirectional"] is False
    assert result.best_validation.metrics["accuracy"] >= 0.9

    model_dir = save_model(
        result.model,
        result.vocab,
        result.labels,
        max_tokens=result.max_tokens,
        path=tmp_path / "plain_rnn",
    )
    loaded_model, loaded_vocab, loaded_labels, max_tokens = load_model(model_dir)
    assert loaded_model.config["cell_type"] == "rnn"
    assert loaded_model.config["bidirectional"] is False
    label, conf = predict_category(
        loaded_model,
        loaded_vocab,
        "python docker kubernetes",
        loaded_labels,
        max_tokens=max_tokens,
        device="cpu",
    )
    assert label == "ENGINEERING"
    assert 0.0 <= conf <= 1.0
