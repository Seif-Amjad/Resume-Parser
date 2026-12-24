"""Train and evaluate the TF-IDF + Logistic Regression category baseline.

Run from the repository root:

    python scripts/train_category_baseline.py

The model is tuned with 3-fold cross-validation on the training split and
checked on the validation split. The test split stays sealed until the final
evaluation phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resumind.classification.baseline import (
    DEFAULT_CLASS_WEIGHTS,
    DEFAULT_CV_FOLDS,
    DEFAULT_C_VALUES,
    DEFAULT_MAX_FEATURES,
    DEFAULT_MIN_DF,
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_NGRAM_RANGE,
    DEFAULT_VALIDATION_METRICS_PATH,
    MODEL_ARTIFACT_RELATIVE_PATH,
    MODEL_CARD_RELATIVE_PATH,
    MODEL_NAME,
    evaluate_model,
    save_model,
    train_baseline,
)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip GridSearchCV and use the default C and class_weight.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help=f"Maximum TF-IDF vocabulary size (default: {DEFAULT_MAX_FEATURES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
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
    current_labels = sorted(frame["label"].astype(str).unique())
    if labels != current_labels:
        raise ValueError("Committed labels do not match the current dataset labels")

    return train, validation, test, record, dataset_sha256, labels


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train, validation, test, record, dataset_sha256, labels = load_training_data()

    result = train_baseline(
        train,
        seed=args.seed,
        tune=not args.no_tune,
        max_features=args.max_features,
    )
    metrics = evaluate_model(result.model, validation, labels=result.labels)

    model_path = save_model(result.model, DEFAULT_MODEL_PATH)
    model_size_bytes = model_path.stat().st_size
    model_card = {
        "model": MODEL_NAME,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": DATASET_HANDLE,
        "dataset_sha256": dataset_sha256,
        "split_file": DEFAULT_SPLIT_PATH.as_posix(),
        "seed": args.seed,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "test_evaluated": False,
        "labels": result.labels,
        "tuning": {
            "enabled": result.tuned,
            "cv_folds": DEFAULT_CV_FOLDS,
            "scoring": "f1_macro",
            "c_values": list(DEFAULT_C_VALUES),
            "class_weights": list(DEFAULT_CLASS_WEIGHTS),
            "best_params": result.best_params,
            "best_cv_macro_f1": result.cv_macro_f1,
        },
        "vectorizer": {
            "max_features": args.max_features,
            "min_df": DEFAULT_MIN_DF,
            "ngram_range": list(DEFAULT_NGRAM_RANGE),
            "stop_words": "english",
            "sublinear_tf": True,
        },
        "validation": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        "artifact": {
            "path": MODEL_ARTIFACT_RELATIVE_PATH.as_posix(),
            "size_bytes": model_size_bytes,
            "size_mb": round(model_size_bytes / (1024 * 1024), 2),
        },
        "library_versions": {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    write_json(model_card, DEFAULT_MODEL_CARD_PATH)
    write_json(metrics, DEFAULT_VALIDATION_METRICS_PATH)

    summary = {
        "best_params": result.best_params,
        "cv_macro_f1": result.cv_macro_f1,
        "validation": model_card["validation"],
        "top_confusions": metrics["top_confusions"][:5],
        "model": MODEL_ARTIFACT_RELATIVE_PATH.as_posix(),
        "model_size_mb": model_card["artifact"]["size_mb"],
        "model_card": MODEL_CARD_RELATIVE_PATH.as_posix(),
        "validation_metrics": DEFAULT_VALIDATION_METRICS_PATH.as_posix(),
        "test_rows_sealed": len(test),
        "split_created_at": record.get("created_at"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
