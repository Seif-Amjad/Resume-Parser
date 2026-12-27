"""Slow tests for the DistilBERT classifier (require torch and transformers)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.mark.slow
def test_resume_chunk_dataset_and_label_validation(tmp_path):
    from transformers import AutoTokenizer

    from resumind.classification.distilbert import (
        ResumeChunkDataset,
        load_model,
        predict_batch,
        resolve_device,
    )

    model_dir = Path("models/distilbert_category")
    if not model_dir.exists():
        pytest.skip("models/distilbert_category not trained locally")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    dataset = ResumeChunkDataset(
        ["Python SQL developer " * 300, ""],
        ["INFORMATION-TECHNOLOGY", "CHEF"],
        tokenizer,
        ["CHEF", "INFORMATION-TECHNOLOGY"],
        max_length=512,
        stride=128,
    )
    assert dataset.resume_count == 2
    assert dataset.chunk_count >= 3

    model, loaded_tokenizer, labels = load_model(model_dir)
    assert len(labels) == 24
    probs, preds = predict_batch(
        model,
        loaded_tokenizer,
        [
            "Senior Python software engineer with Django, Docker, PostgreSQL, AWS, REST APIs.",
            "Executive pastry chef managing hotel bakery kitchen, desserts, and food safety.",
        ],
        labels,
        device=resolve_device(None),
    )
    assert probs.shape == (2, 24)
    assert probs.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-4)
    assert preds[0] == "INFORMATION-TECHNOLOGY"
    assert preds[1] == "CHEF"

    # Tampered labels.json must be rejected loudly.
    bad_dir = tmp_path / "bad_labels"
    bad_dir.mkdir()
    for fname in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        src = model_dir / fname
        if src.exists():
            (bad_dir / fname).write_bytes(src.read_bytes())
    (bad_dir / "labels.json").write_text(json.dumps({"labels": ["ONLY_ONE"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Label count mismatch"):
        load_model(bad_dir)
