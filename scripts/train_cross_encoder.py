"""Fine-tune the cross-encoder on the fit dataset, with masked resumes.

Run from the repository root, after scripts/prepare_fit_data.py:
    python scripts/train_cross_encoder.py

Starts from cross-encoder/ms-marco-MiniLM-L-6-v2 with a new 3-label head,
trains on train, measures validation macro-F1 after every epoch and keeps
the best epoch in models/cross_encoder/. The test split is not used here.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import get_linear_schedule_with_warmup

from resumind.ranking.cross_encoder import (
    BASE_MODEL,
    MAX_LENGTH,
    class_weights,
    encode_pairs,
    load_model,
    make_batches,
    mask_resumes,
    predict_probabilities,
    probabilities_to_labels,
    token_share,
)
from resumind.ranking.metrics import fit_metrics

DATA_DIR = Path("data/processed/fit")  # written by prepare_fit_data.py
MODEL_DIR = Path("models/cross_encoder")  # git-ignored (about 90 MB)
RESULTS_FILE = Path("results/cross_encoder_training.json")  # committed

SEED = 42
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.1  # first 10% of steps: learning rate grows from 0
PRINT_EVERY = 50  # steps


def set_seed(seed):
    """Same seed for every random number generator, so runs can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_token_share(share):
    print(f"Token share over {share['pairs']} train pairs ({share['pairs_cut']} were cut to {MAX_LENGTH} tokens):")
    print(f"  job description: {share['job_tokens_kept']} kept of {share['job_tokens_full']} on average")
    print(f"  resume:          {share['resume_tokens_kept']} kept of {share['resume_tokens_full']} on average")


def train_one_epoch(model, tokenizer, train, optimizer, scheduler, loss_fn, epoch, device):
    """One pass over the train rows in a shuffled order. Returns the average loss."""
    model.train()
    batches = make_batches(train, BATCH_SIZE, shuffle=True, seed=SEED + epoch)
    total_loss = 0.0

    for step, batch in enumerate(batches, start=1):
        rows = train.iloc[batch]
        inputs = encode_pairs(tokenizer, rows["job_description"], rows["resume"]).to(device)
        labels = torch.tensor(rows["label_id"].values, device=device)

        loss = loss_fn(model(**inputs).logits, labels)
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


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Masking resumes ...")
    train = mask_resumes(pd.read_parquet(DATA_DIR / "train.parquet"))
    validation = mask_resumes(pd.read_parquet(DATA_DIR / "validation.parquet"))

    tokenizer, model = load_model(BASE_MODEL)
    model.to(device)

    share = token_share(tokenizer, train["job_description"], train["resume"])
    print_token_share(share)

    weights = class_weights(train["label_id"].values)
    print("Class weights (No / Potential / Good):", weights)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(make_batches(train, BATCH_SIZE))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_SHARE * total_steps), total_steps)

    history = []
    best_epoch = None
    best_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(model, tokenizer, train, optimizer, scheduler, loss_fn, epoch, device)
        probabilities = predict_probabilities(model, tokenizer, validation)
        metrics = fit_metrics(list(validation["label"]), probabilities_to_labels(probabilities))
        minutes = (time.time() - start) / 60

        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "minutes": round(minutes, 1), "validation": metrics})
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, validation accuracy {metrics['accuracy']:.3f}, "
              f"macro-F1 {metrics['macro_f1']:.3f} ({minutes:.1f} min)")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"  best so far, saved to {MODEL_DIR}")

    report = {
        "base_model": BASE_MODEL,
        "masked_resumes": True,
        "max_length": MAX_LENGTH,
        "truncation": "longest_first",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_share": WARMUP_SHARE,
        "class_weights": weights,
        "device": device,
        "token_share": share,
        "best_epoch": best_epoch,
        "history": history,
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch: {best_epoch} (validation macro-F1 {best_f1:.3f}). Saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
