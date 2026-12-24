"""Train and validate the Bidirectional GRU (BiGRU) category classifier.

Run from the repository root:

    python scripts/train_category_rnn.py

Uses the exact same committed train/validation split as the TF-IDF baseline and
DistilBERT classifier, leaving the held-out test split sealed. Checkpoints are
saved under ``models/bigru_category/`` (gitignored), while the model card and
validation metrics are written to the committed artifact/report directories.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resumind.classification.data import (
    DATASET_HANDLE,
    DEFAULT_RAW_PATH,
    DEFAULT_SEED,
    DEFAULT_SPLIT_PATH,
    check_no_leakage,
    load_raw_dataset,
    load_split,
    prepare_frame,
    sha256_file,
    splits_from_metadata,
    write_json,
)
from resumind.classification.labels import load_labels
from resumind.classification.rnn import (
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_VALIDATION_METRICS_PATH,
    MODEL_NAME,
    directory_size_bytes,
    save_model,
    train_bigru,
)
from resumind.classification.rnn_data import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_VOCAB,
    DEFAULT_MIN_FREQ,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-vocab", type=int, default=DEFAULT_MAX_VOCAB)
    parser.add_argument("--min-freq", type=int, default=DEFAULT_MIN_FREQ)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD_PATH)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION_METRICS_PATH)
    parser.add_argument(
        "--no-class-weights",
        action="store_false",
        dest="use_class_weights",
        help="Disable inverse-frequency class weights in CrossEntropyLoss.",
    )
    return parser.parse_args(argv)


def load_training_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, str, list[str]]:
    if not DEFAULT_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Split file not found: {DEFAULT_SPLIT_PATH}. "
            "Run `python scripts/prepare_category_data.py` first."
        )
    raw = load_raw_dataset(DEFAULT_RAW_PATH)
    frame = prepare_frame(raw)
    dataset_sha256 = sha256_file(DEFAULT_RAW_PATH)
    record = load_split(DEFAULT_SPLIT_PATH)
    train, validation, test = splits_from_metadata(frame, record, dataset_sha256)
    check_no_leakage(train, validation, test)

    labels = load_labels()
    if labels != sorted(frame["label"].astype(str).unique()):
        raise ValueError("Committed labels do not match the current dataset labels")
    return train, validation, test, record, dataset_sha256, labels


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train, validation, test, record, dataset_sha256, labels = load_training_data()

    result = train_bigru(
        train,
        validation,
        labels,
        max_vocab=args.max_vocab,
        min_freq=args.min_freq,
        max_tokens=args.max_tokens,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        patience=args.patience,
        use_class_weights=args.use_class_weights,
        seed=args.seed,
        device=args.device,
    )
    model_path = save_model(
        result.model,
        result.vocab,
        result.labels,
        max_tokens=result.max_tokens,
        path=args.output_dir,
    )
    size_bytes = directory_size_bytes(model_path)
    metrics = result.best_validation.metrics

    model_card = {
        "model": MODEL_NAME,
        "architecture": "Embedding + 2-layer BiGRU + masked mean/max pooling + LayerNorm + Linear",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": DATASET_HANDLE,
        "dataset_sha256": dataset_sha256,
        "split_file": DEFAULT_SPLIT_PATH.as_posix(),
        "seed": args.seed,
        "rows": {
            "train": len(train),
            "validation": len(validation),
            "test_sealed": len(test),
        },
        "vocab_size": len(result.vocab),
        "test_evaluated": False,
        "labels": result.labels,
        "hyperparameters": {
            "max_vocab": args.max_vocab,
            "min_freq": args.min_freq,
            "max_tokens": args.max_tokens,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "patience": args.patience,
            "class_weights": args.use_class_weights,
        },
        "best_epoch": result.best_epoch,
        "epochs_run": len(result.history),
        "history": result.history,
        "validation": {
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        "artifact": {
            "path": args.output_dir.as_posix(),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
        },
        "device": result.device,
        "library_versions": {
            "torch": torch.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    write_json(model_card, args.model_card)
    write_json(metrics, args.validation_output)

    print(
        json.dumps(
            {
                "best_epoch": result.best_epoch,
                "epochs_run": len(result.history),
                "vocab_size": len(result.vocab),
                "validation": model_card["validation"],
                "top_confusions": metrics["top_confusions"][:5],
                "model": args.output_dir.as_posix(),
                "model_size_mb": model_card["artifact"]["size_mb"],
                "model_card": args.model_card.as_posix(),
                "validation_metrics": args.validation_output.as_posix(),
                "test_rows_sealed": len(test),
                "split_created_at": record.get("created_at"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
