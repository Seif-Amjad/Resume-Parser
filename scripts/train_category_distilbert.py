"""Fine-tune and validate the DistilBERT category classifier.

Run from the repository root after installing the ML requirements:

    python scripts/train_category_distilbert.py

The script trains on the committed train split, selects the best epoch on the
validation split, and keeps the test split sealed. Model weights are written to
``models/distilbert_category`` (gitignored); the model card and validation
metrics are written to the committed artifact and report folders.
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
import transformers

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
from resumind.classification.distilbert import (
    BASE_MODEL_NAME,
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_VALIDATION_METRICS_PATH,
    MODEL_NAME,
    directory_size_bytes,
    save_model,
    train_distilbert,
)
from resumind.classification.labels import load_labels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        default=BASE_MODEL_NAME,
        help=f"Hugging Face base model (default: {BASE_MODEL_NAME}).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum DistilBERT tokens per chunk (default: 512).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Token overlap between chunks (default: 128).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD_PATH)
    parser.add_argument(
        "--validation-output",
        type=Path,
        default=DEFAULT_VALIDATION_METRICS_PATH,
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_false",
        dest="use_class_weights",
        help="Disable inverse-frequency loss weights.",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable mixed precision on CUDA (default: automatic).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional stratified cap for smoke tests.",
    )
    parser.add_argument(
        "--max-validation-rows",
        type=int,
        default=None,
        help="Optional stratified cap for smoke tests.",
    )
    return parser.parse_args(argv)


def sample_rows(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Return a deterministic stratified sample, or the frame unchanged."""
    if limit is None or limit >= len(frame):
        return frame
    if limit < 1:
        raise ValueError("Row limits must be at least 1")

    label_count = int(frame["label"].nunique())
    per_label = max(1, limit // label_count)
    parts = [
        part.sample(n=min(per_label, len(part)), random_state=seed)
        for _, part in frame.groupby("label", sort=True)
    ]
    sampled = pd.concat(parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled.head(limit).reset_index(drop=True)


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
    current_labels = sorted(frame["label"].astype(str).unique())
    if labels != current_labels:
        raise ValueError("Committed labels do not match the current dataset labels")

    return train, validation, test, record, dataset_sha256, labels


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train, validation, test, record, dataset_sha256, labels = load_training_data()
    train = sample_rows(train, args.max_train_rows, args.seed)
    validation = sample_rows(validation, args.max_validation_rows, args.seed)
    if args.use_class_weights and set(train["label"].astype(str)) != set(labels):
        missing = sorted(set(labels) - set(train["label"].astype(str)))
        raise ValueError(
            f"Sampled training split is missing labels {missing}; "
            "increase --max-train-rows or pass --no-class-weights."
        )

    result = train_distilbert(
        train,
        validation,
        labels,
        model_name=args.model_name,
        max_length=args.max_length,
        stride=args.stride,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        use_class_weights=args.use_class_weights,
        fp16=args.fp16,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
    )
    model_path = save_model(result.model, result.tokenizer, result.labels, args.output_dir)
    model_size_bytes = directory_size_bytes(model_path)
    metrics = result.best_validation.metrics

    model_card = {
        "model": MODEL_NAME,
        "base_model": args.model_name,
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
        "chunks": {
            "train": result.train_chunks,
            "validation": result.validation_chunks,
        },
        "test_evaluated": False,
        "labels": result.labels,
        "hyperparameters": {
            "max_length": args.max_length,
            "stride": args.stride,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size or args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_grad_norm": args.max_grad_norm,
            "class_weights": args.use_class_weights,
            "fp16": result.used_fp16,
            "patience": args.patience,
        },
        "best_epoch": result.best_epoch,
        "history": result.history,
        "validation": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        "artifact": {
            "path": args.output_dir.as_posix(),
            "size_bytes": model_size_bytes,
            "size_mb": round(model_size_bytes / (1024 * 1024), 2),
        },
        "device": result.device,
        "library_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    write_json(model_card, args.model_card)
    write_json(metrics, args.validation_output)

    summary = {
        "best_epoch": result.best_epoch,
        "validation": model_card["validation"],
        "history": result.history,
        "train_chunks": result.train_chunks,
        "validation_chunks": result.validation_chunks,
        "model": args.output_dir.as_posix(),
        "model_size_mb": model_card["artifact"]["size_mb"],
        "model_card": args.model_card.as_posix(),
        "validation_metrics": args.validation_output.as_posix(),
        "test_rows_sealed": len(test),
        "split_created_at": record.get("created_at"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
