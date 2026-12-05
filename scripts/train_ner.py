"""Fine-tune distilbert-base-cased for BIO NER on sliding windows.

Run from the repository root, after scripts/prepare_ner_data.py:
    python scripts/train_ner.py

Each resume is encoded into overlapping 512-token windows (128-token stride),
trained on train.jsonl and measured on val.jsonl after every epoch. The best
epoch by validation entity micro-F1 is kept in models/ner/. The test split is
not read here; it is reserved for the final evaluation.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import get_linear_schedule_with_warmup

from resumind.parsing.ner import (
    BASE_MODEL,
    MAX_LENGTH,
    STRIDE,
    collate_windows,
    encode_document_windows,
    load_ner_model,
    predict_tags,
)
from resumind.parsing.ner_metrics import ner_metrics

DATA_DIR = Path("data/processed/ner")  # written by prepare_ner_data.py
MODEL_DIR = Path("models/ner")  # git-ignored (about 260 MB)
RESULTS_FILE = Path("results/ner_training.json")  # committed

SEED = 42
EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.1  # first 10% of steps: learning rate grows from 0
PRINT_EVERY = 25  # steps


def set_seed(seed):
    """Same seed for every random number generator, so runs can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_documents(path):
    """Read BIO-tagged documents from one JSONL split."""
    documents = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))
    return documents


def encode_documents(tokenizer, documents, max_length=MAX_LENGTH, stride=STRIDE):
    """All sliding windows of all documents, in document order."""
    windows = []
    for document in documents:
        windows.extend(
            encode_document_windows(
                tokenizer,
                document["tokens"],
                document["tags"],
                max_length=max_length,
                stride=stride,
            )
        )
    return windows


def window_stats(train_documents, train_windows, val_documents, val_windows):
    """Small summary of how many windows each split became."""
    return {
        "train_documents": len(train_documents),
        "train_windows": len(train_windows),
        "avg_windows_per_doc": round(len(train_windows) / len(train_documents), 2),
        "val_documents": len(val_documents),
        "val_windows": len(val_windows),
    }


def make_batches(count, batch_size, shuffle=False, seed=0):
    """Positions 0..count-1 in groups of batch_size, shuffled with a fixed seed if asked."""
    order = list(range(count))
    if shuffle:
        random.Random(seed).shuffle(order)

    batches = []
    for start in range(0, count, batch_size):
        batches.append(order[start:start + batch_size])
    return batches


def train_one_epoch(model, train_windows, optimizer, scheduler, pad_token_id, epoch, device):
    """One pass over the train windows in a shuffled order. Returns the average loss."""
    model.train()
    batches = make_batches(len(train_windows), BATCH_SIZE, shuffle=True, seed=SEED + epoch)
    total_loss = 0.0

    for step, batch_indices in enumerate(batches, start=1):
        batch_windows = []
        for index in batch_indices:
            batch_windows.append(train_windows[index])
        batch = collate_windows(batch_windows, pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        loss.backward()
        # Keep updates small and stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        if step % PRINT_EVERY == 0:
            print(f"  epoch {epoch} step {step}/{len(batches)} loss {total_loss / step:.4f}")

    return total_loss / len(batches)


def evaluate(model, tokenizer, documents):
    """Strict entity-level metrics of the model on one split."""
    true_sequences = []
    predicted_sequences = []
    for document in documents:
        true_sequences.append(document["tags"])
        predicted_sequences.append(predict_tags(model, tokenizer, document["tokens"]))
    return ner_metrics(true_sequences, predicted_sequences)


def metrics_summary(metrics):
    """The overall scores of a metrics dict, without the per-label detail."""
    return {
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "micro_f1": metrics["micro_f1"],
        "macro_f1": metrics["macro_f1"],
    }


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_documents = load_documents(DATA_DIR / "train.jsonl")
    val_documents = load_documents(DATA_DIR / "val.jsonl")

    tokenizer, model = load_ner_model(BASE_MODEL)
    model.to(device)

    train_windows = encode_documents(tokenizer, train_documents)
    val_windows = encode_documents(tokenizer, val_documents)
    stats = window_stats(train_documents, train_windows, val_documents, val_windows)
    print(
        f"Windows: {stats['train_windows']} for {stats['train_documents']} train documents "
        f"({stats['avg_windows_per_doc']} per document), {stats['val_windows']} for "
        f"{stats['val_documents']} validation documents"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(make_batches(len(train_windows), BATCH_SIZE))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_SHARE * total_steps), total_steps)

    history = []
    best_epoch = None
    best_metrics = None
    best_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(
            model,
            train_windows,
            optimizer,
            scheduler,
            tokenizer.pad_token_id,
            epoch,
            device,
        )
        metrics = evaluate(model, tokenizer, val_documents)
        minutes = (time.time() - start) / 60

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "minutes": round(minutes, 1),
                "validation": metrics_summary(metrics),
            }
        )
        print(
            f"Epoch {epoch}: train loss {train_loss:.4f}, validation micro-F1 "
            f"{metrics['micro_f1']:.3f}, macro-F1 {metrics['macro_f1']:.3f} ({minutes:.1f} min)"
        )

        if metrics["micro_f1"] > best_f1:
            best_f1 = metrics["micro_f1"]
            best_epoch = epoch
            best_metrics = metrics
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"  best so far, saved to {MODEL_DIR}")

    report = {
        "base_model": BASE_MODEL,
        "max_length": MAX_LENGTH,
        "stride": STRIDE,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_share": WARMUP_SHARE,
        "device": device,
        "note": (
            f"The NER model's best epoch ({best_epoch}) was selected on validation, "
            "so these validation scores are slightly optimistic; the unbiased "
            "evaluation comes from the held-out test set."
        ),
        "window_stats": stats,
        "best_epoch": best_epoch,
        "best_validation": best_metrics,
        "history": history,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch: {best_epoch} (validation micro-F1 {best_f1:.3f}). Saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
