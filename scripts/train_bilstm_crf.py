"""Train the BiLSTM-CRF tagger for NER and score it on the test split.

Run from the repository root, after scripts/prepare_ner_data.py:
    python scripts/train_bilstm_crf.py

The model starts from random weights and sees one resume per step. The best
epoch by validation entity micro-F1 is kept in models/bilstm_crf/, and only
that model is scored on the 21 test resumes, once.

Scores are strict entity-level, over all 10 labels, the same as "ner_only"
in results/ner_test.json. Saves results/bilstm_crf_ner.json.
"""

import json
import random
import time
from pathlib import Path

import torch

from resumind.parsing.bilstm_crf import (
    DEFAULT_MODEL_FILE,
    BiLstmCrf,
    load_model,
    predict_tags,
    save_model,
)
from resumind.parsing.bilstm_vocab import build_characters, build_vocabulary, line_starts
from resumind.parsing.ner import LABEL_TO_ID
from resumind.parsing.ner_data import DATASET_NAME
from resumind.parsing.ner_metrics import ner_metrics

DATA_DIR = Path("data/processed/ner")  # written by prepare_ner_data.py
DISTILBERT_FILE = Path("results/ner_test.json")
RESULTS_FILE = Path("results/bilstm_crf_ner.json")  # committed

SEED = 42
EPOCHS = 30
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 100
DROPOUT = 0.5
MIN_COUNT = 2  # rarer words are read as unknown words
MAX_GRADIENT = 5.0


def set_seed(seed):
    """Same seed for every random number generator, so runs can be repeated."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_documents(name):
    """The BIO-tagged resumes of one split, with a line-start flag per token."""
    documents = []
    with open(DATA_DIR / f"{name}.jsonl", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                document = json.loads(line)
                document["line_starts"] = line_starts(document["text"], document["token_spans"])
                documents.append(document)
    return documents


def train_one_epoch(model, documents, optimizer, epoch, device):
    """One pass over the train resumes in a shuffled order. Returns the average loss."""
    model.train()
    order = list(range(len(documents)))
    random.Random(SEED + epoch).shuffle(order)
    total_loss = 0.0

    for index in order:
        document = documents[index]
        tag_ids = torch.tensor([LABEL_TO_ID[tag] for tag in document["tags"]], device=device)
        scores = model(document["tokens"], document["line_starts"])
        loss = model.loss(scores, tag_ids)

        optimizer.zero_grad()
        loss.backward()
        # Keep updates small and stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(documents)


def evaluate(model, documents):
    """Strict entity-level metrics of the model on one split."""
    true_sequences = []
    predicted_sequences = []
    for document in documents:
        true_sequences.append(document["tags"])
        predicted_sequences.append(
            predict_tags(model, document["tokens"], document["line_starts"])
        )
    return ner_metrics(true_sequences, predicted_sequences)


def print_comparison(bilstm, distilbert):
    print(f"\n{'test F1':20} {'BiLSTM-CRF':>11} {'DistilBERT':>11}")
    for label in bilstm["per_label"]:
        bilstm_f1 = bilstm["per_label"][label]["f1"]
        distilbert_f1 = distilbert["per_label"][label]["f1"]
        print(f"{label:20} {bilstm_f1:>11.3f} {distilbert_f1:>11.3f}")
    for name in ("micro_f1", "macro_f1"):
        print(f"{name:20} {bilstm[name]:>11.3f} {distilbert[name]:>11.3f}")


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_documents = load_documents("train")
    val_documents = load_documents("val")
    token_lists = [document["tokens"] for document in train_documents]
    vocabulary = build_vocabulary(token_lists, min_count=MIN_COUNT)
    characters = build_characters(token_lists)
    print(f"Vocabulary: {len(vocabulary)} words, {len(characters)} characters")

    model = BiLstmCrf(vocabulary, characters, hidden_size=HIDDEN_SIZE, dropout=DROPOUT)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_epoch = None
    best_metrics = None
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_documents, optimizer, epoch, device)
        metrics = evaluate(model, val_documents)
        seconds = time.time() - start

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "micro_f1": metrics["micro_f1"],
                "macro_f1": metrics["macro_f1"],
            }
        )
        print(
            f"Epoch {epoch}: train loss {train_loss:.4f}, validation micro-F1 "
            f"{metrics['micro_f1']:.3f}, macro-F1 {metrics['macro_f1']:.3f} ({seconds:.0f} s)"
        )

        if best_metrics is None or metrics["micro_f1"] > best_metrics["micro_f1"]:
            best_epoch = epoch
            best_metrics = metrics
            save_model(model)
    print(f"Best epoch: {best_epoch}, saved to {DEFAULT_MODEL_FILE}")

    model = load_model()
    model.to(device)
    test_documents = load_documents("test")
    test_metrics = evaluate(model, test_documents)
    report = {
        "dataset": DATASET_NAME,
        "documents": {
            "train": len(train_documents),
            "val": len(val_documents),
            "test": len(test_documents),
        },
        "note": (
            "The settings and the epoch were picked on validation by micro-F1; "
            "test was scored once. The LSTM also gets a flag for the first word of each "
            "line, which DistilBERT does not."
        ),
        "settings": {
            "seed": SEED,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "hidden_size": HIDDEN_SIZE,
            "dropout": DROPOUT,
            "min_count": MIN_COUNT,
        },
        "device": device,
        "best_epoch": best_epoch,
        "validation": best_metrics,
        "test": test_metrics,
        "history": history,
    }
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    distilbert = json.loads(DISTILBERT_FILE.read_text(encoding="utf-8"))["ner_only"]
    print_comparison(test_metrics, distilbert)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
