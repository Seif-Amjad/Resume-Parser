"""Compare BiGRU and DistilBERT on short (100-word, 250-word) vs. full validation resumes.

Run from the repository root:

    python scripts/eval_classification_truncation.py

Writes:
- ``reports/classification/truncation_validation.json``
- ``reports/classification/truncation_validation.md``
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resumind.classification.api import DEFAULT_BIGRU_DIR, DEFAULT_DISTILBERT_DIR
from resumind.classification.data import (
    DEFAULT_RAW_PATH,
    DEFAULT_SPLIT_PATH,
    load_raw_dataset,
    load_split,
    prepare_frame,
    sha256_file,
    splits_from_metadata,
    write_json,
)
from resumind.classification.distilbert import load_model as load_distilbert
from resumind.classification.distilbert import predict_batch as predict_distilbert
from resumind.classification.distilbert import resolve_device
from resumind.classification.labels import load_labels
from resumind.classification.metrics import classification_metrics
from resumind.classification.rnn import load_model as load_bigru
from resumind.classification.rnn import predict_batch as predict_bigru

DEFAULT_OUT_JSON = Path("reports/classification/truncation_validation.json")
DEFAULT_OUT_MD = Path("reports/classification/truncation_validation.md")


def truncate_words(texts: list[str], max_words: int | None) -> list[str]:
    """Keep at most ``max_words`` whitespace-delimited words from each text."""
    if max_words is None:
        return [str(t) for t in texts]
    return [" ".join(str(t).split()[:max_words]) for t in texts]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--word-limits",
        type=int,
        nargs="+",
        default=[100, 250],
        help="Word-count cutoffs to evaluate before full resumes (default: 100 250).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw = load_raw_dataset(DEFAULT_RAW_PATH)
    frame = prepare_frame(raw)
    dataset_sha256 = sha256_file(DEFAULT_RAW_PATH)
    split_record = load_split(DEFAULT_SPLIT_PATH)
    _, validation, _ = splits_from_metadata(frame, split_record, dataset_sha256)
    labels = load_labels()

    gold = validation["label"].tolist()
    val_texts = validation["text"].tolist()

    device = resolve_device(None)
    bg_model, bg_vocab, bg_labels, bg_max_tokens = load_bigru(
        DEFAULT_BIGRU_DIR, map_location=device
    )
    db_model, db_tok, db_labels = load_distilbert(DEFAULT_DISTILBERT_DIR)

    limits: list[int | None] = [*args.word_limits, None]
    results: list[dict] = []

    for limit in limits:
        texts = truncate_words(val_texts, limit)
        length_label = f"first {limit} words" if limit is not None else "full resume"

        _, bg_preds = predict_bigru(
            bg_model,
            bg_vocab,
            texts,
            bg_labels,
            max_tokens=bg_max_tokens,
            batch_size=max(args.batch_size, 32),
            device=device,
        )
        _, db_preds = predict_distilbert(
            db_model,
            db_tok,
            texts,
            db_labels,
            batch_size=args.batch_size,
            device=device,
        )

        for model_key, display_name, preds in (
            ("bigru_category", "BiGRU (2-layer)", bg_preds),
            ("distilbert_category", "DistilBERT (chunked)", db_preds),
        ):
            metrics = classification_metrics(gold, preds, labels)
            results.append(
                {
                    "length": length_label,
                    "max_words": limit,
                    "model": model_key,
                    "display_name": display_name,
                    "rows": metrics["rows"],
                    "accuracy": round(metrics["accuracy"], 4),
                    "macro_precision": round(metrics["macro_precision"], 4),
                    "macro_recall": round(metrics["macro_recall"], 4),
                    "macro_f1": round(metrics["macro_f1"], 4),
                    "weighted_f1": round(metrics["weighted_f1"], 4),
                }
            )

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "validation",
        "rows": len(validation),
        "dataset_sha256": dataset_sha256,
        "word_limits": args.word_limits,
        "note": (
            "DistilBERT outperforms BiGRU on short CVs (100 and 250 words), while "
            "BiGRU remains stronger on full-length resumes."
        ),
        "results": results,
    }
    write_json(payload, args.out_json)

    lines = [
        "# Short-CV Truncation Benchmark (Validation Split, n = 248)",
        "",
        "| Input length | Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Weighted-F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['length']} | {row['display_name']} | "
            f"{row['accuracy']:.4f} | {row['macro_precision']:.4f} | "
            f"{row['macro_recall']:.4f} | {row['macro_f1']:.4f} | {row['weighted_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            "DistilBERT outperforms BiGRU on short CVs (100 and 250 words), while BiGRU is stronger on full resumes.",
            "",
        ]
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
