"""Convert the DataTurks resume NER export to BIO-tagged JSONL files.

Run from the repository root:  python scripts/prepare_ner_data.py

The 80/10/10 split comes from data/splits/ner_split_indices.json, which is
committed so everyone uses the same resumes. To make a new split, delete that
file first. The processed files are written to data/processed/ner/ (git-ignored).
"""

import json
from pathlib import Path

from resumind.parsing.ner_data import (
    BIO_LABELS,
    DATASET_NAME,
    ENTITY_LABELS,
    file_sha256,
    load_dataturks,
    load_or_make_ner_splits,
    spans_to_bio,
    tokenize_with_spans,
)

RAW_FILE = Path("data/raw/Entity Recognition in Resumes.json")
OUT_DIR = Path("data/processed/ner")  # git-ignored
SPLIT_FILE = Path("data/splits/ner_split_indices.json")  # committed
SEED = 42


def make_example(record):
    """Turn one cleaned record into a token/tag training example."""
    tokens = []
    token_spans = []
    for token, start, end in tokenize_with_spans(record["text"]):
        tokens.append(token)
        token_spans.append([start, end])

    tags = spans_to_bio(record["text"], record["entities"])
    return {
        "id": record["id"],
        "text": record["text"],
        "tokens": tokens,
        "token_spans": token_spans,
        "tags": tags,
        "entities": record["entities"],
    }


def make_examples(records):
    examples = []
    for record in records:
        examples.append(make_example(record))
    return examples


def write_jsonl(path, examples):
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def entity_counts(examples):
    """Count entities per label, including labels that do not occur in the split."""
    counts = {}
    for label in ENTITY_LABELS:
        counts[label] = 0
    for example in examples:
        for entity in example["entities"]:
            counts[entity["label"]] += 1
    return counts


def split_stats(examples):
    tokens = 0
    for example in examples:
        tokens += len(example["tokens"])
    return {
        "documents": len(examples),
        "tokens": tokens,
        "entities": entity_counts(examples),
    }


def labels_info():
    label_to_id = {}
    for index, label in enumerate(BIO_LABELS):
        label_to_id[label] = index
    return {
        "entity_labels": ENTITY_LABELS,
        "bio_labels": BIO_LABELS,
        "label_to_id": label_to_id,
    }


def make_stats(train, val, test, load_stats):
    return {
        "dataset": DATASET_NAME,
        "seed": SEED,
        "documents": load_stats["documents"],
        "annotation_points": load_stats["annotation_points"],
        "entities": load_stats["entities"],
        "dropped": {
            "duplicate_documents_dropped": load_stats["duplicate_documents_dropped"],
            "unknown_spans_dropped": load_stats["unknown_spans_dropped"],
            "empty_spans_dropped": load_stats["empty_spans_dropped"],
            "overlapping_spans_dropped": load_stats["overlapping_spans_dropped"],
            "overlapping_spans_dropped_by_label": load_stats["overlapping_spans_dropped_by_label"],
        },
        "splits": {
            "train": split_stats(train),
            "val": split_stats(val),
            "test": split_stats(test),
        },
    }


def main():
    records, load_stats = load_dataturks(RAW_FILE)
    dataset_sha256 = file_sha256(RAW_FILE)
    train_records, val_records, test_records = load_or_make_ner_splits(
        records, SPLIT_FILE, seed=SEED, dataset_sha256=dataset_sha256
    )

    train = make_examples(train_records)
    val = make_examples(val_records)
    test = make_examples(test_records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "train.jsonl", train)
    write_jsonl(OUT_DIR / "val.jsonl", val)
    write_jsonl(OUT_DIR / "test.jsonl", test)
    (OUT_DIR / "labels.json").write_text(json.dumps(labels_info(), indent=2) + "\n", encoding="utf-8")

    stats = make_stats(train, val, test, load_stats)
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
