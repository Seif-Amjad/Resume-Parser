"""Recurrent neural sequence models (plain RNN and BiGRU) for resume categories.

Sits between the classical TF-IDF + Logistic Regression baseline and the
fine-tuned DistilBERT transformer so the report compares four distinct model
families on the exact same stratified split:

- TF-IDF + Logistic Regression (classical linear baseline)
- Plain 2-layer ``nn.RNN`` (tanh, unidirectional)
- 2-layer Bidirectional ``nn.GRU`` (gated recurrent network)
- Fine-tuned DistilBERT (transformer with overlapping chunking)
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

from resumind.classification.chunking import compute_class_weights, top_label
from resumind.classification.metrics import classification_metrics
from resumind.classification.rnn_data import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_VOCAB,
    DEFAULT_MIN_FREQ,
    PAD_ID,
    build_vocab,
    encode_text,
    load_vocab,
    pad_sequences,
    save_vocab,
)

VALID_CELL_TYPES = ("gru", "rnn")
MODEL_NAME = "bigru_category"
RNN_MODEL_NAME = "rnn_category"
DEFAULT_MODEL_DIR = Path("models") / MODEL_NAME
DEFAULT_RNN_MODEL_DIR = Path("models") / RNN_MODEL_NAME
DEFAULT_MODEL_CARD_PATH = (
    Path(__file__).resolve().parent / "artifacts" / f"{MODEL_NAME}_model_card.json"
)
DEFAULT_RNN_MODEL_CARD_PATH = (
    Path(__file__).resolve().parent / "artifacts" / f"{RNN_MODEL_NAME}_model_card.json"
)
DEFAULT_VALIDATION_METRICS_PATH = (
    Path("reports/classification") / f"{MODEL_NAME}_validation.json"
)
DEFAULT_RNN_VALIDATION_METRICS_PATH = (
    Path("reports/classification") / f"{RNN_MODEL_NAME}_validation.json"
)


class ResumeSequenceDataset(Dataset):
    """Variable-length integer token sequences for resume classification."""

    def __init__(
        self,
        texts: Sequence[object],
        labels: Sequence[str] | None,
        vocab: dict[str, int],
        label_order: Sequence[str],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not one string")
        if labels is not None and len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")

        self.label_order = [str(label) for label in label_order]
        label_to_id = {label: index for index, label in enumerate(self.label_order)}
        self.sequences = [encode_text(text, vocab, max_tokens=max_tokens) for text in texts]
        self.resume_labels = [str(label) for label in labels] if labels is not None else None
        self.label_ids = (
            [label_to_id[label] for label in self.resume_labels]
            if self.resume_labels is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[list[int], int | None]:
        label_id = self.label_ids[index] if self.label_ids is not None else None
        return self.sequences[index], label_id


def _collate_batch(
    batch: list[tuple[list[int], int | None]],
) -> dict[str, torch.Tensor]:
    sequences = [item[0] for item in batch]
    padded, lengths = pad_sequences(sequences, pad_id=PAD_ID)
    payload = {
        "input_ids": torch.tensor(padded, dtype=torch.long),
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }
    if batch[0][1] is not None:
        payload["labels"] = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
    return payload


class BiGRUCategoryClassifier(nn.Module):
    """Embedding -> RNN or BiGRU -> masked mean+max pooling -> linear head."""

    def __init__(
        self,
        *,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
        pad_id: int = PAD_ID,
        cell_type: str = "gru",
        bidirectional: bool | None = None,
    ) -> None:
        super().__init__()
        if cell_type not in VALID_CELL_TYPES:
            raise ValueError(f"Unknown cell_type {cell_type!r}; expected one of {VALID_CELL_TYPES}")
        if bidirectional is None:
            bidirectional = cell_type == "gru"

        self.cell_type = cell_type
        self.bidirectional = bool(bidirectional)
        self.config = {
            "vocab_size": int(vocab_size),
            "num_classes": int(num_classes),
            "embed_dim": int(embed_dim),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
            "pad_id": int(pad_id),
            "cell_type": self.cell_type,
            "bidirectional": self.bidirectional,
        }
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embed_dropout = nn.Dropout(dropout)
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if self.cell_type == "gru":
            # Keep attribute name ``gru`` so previously trained BiGRU checkpoints load verbatim.
            self.gru = nn.GRU(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=self.bidirectional,
                dropout=rnn_dropout,
            )
        else:
            self.rnn = nn.RNN(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                nonlinearity="tanh",
                batch_first=True,
                bidirectional=self.bidirectional,
                dropout=rnn_dropout,
            )
        directions = 2 if self.bidirectional else 1
        pooled_dim = hidden_dim * directions * 2  # directions * (mean + max)
        self.norm = nn.LayerNorm(pooled_dim)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(pooled_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embed_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        encoder = self.gru if self.cell_type == "gru" else self.rnn
        packed_out, _ = encoder(packed)
        outputs, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=input_ids.size(1),
        )

        # Mask padding positions so they contribute zero to mean and -inf to max.
        positions = torch.arange(outputs.size(1), device=outputs.device).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(outputs.dtype)

        mean_pool = (outputs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        masked_for_max = outputs.masked_fill(~mask.unsqueeze(-1), torch.finfo(outputs.dtype).min)
        max_pool = masked_for_max.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.classifier(self.head_dropout(self.norm(pooled)))


@dataclass
class RNNEvaluation:
    """Predictions and metrics for one labelled split."""

    metrics: dict
    probabilities: np.ndarray
    predictions: list[str]
    labels: list[str]


@dataclass
class BiGRUTrainingResult:
    """Best trained BiGRU checkpoint, vocabulary, and validation history."""

    model: BiGRUCategoryClassifier
    vocab: dict[str, int]
    labels: list[str]
    max_tokens: int
    best_epoch: int
    best_validation: RNNEvaluation
    history: list[dict]
    train_rows: int
    validation_rows: int
    device: str


def set_seed(seed: int) -> None:
    """Make Python, NumPy, and PyTorch training deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _ensure_device(model: nn.Module, device: torch.device) -> None:
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device != device:
        model.to(device)


def _validate_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    cleaned = frame[["text", "label"]].copy().reset_index(drop=True)
    cleaned["text"] = cleaned["text"].astype(str)
    cleaned["label"] = cleaned["label"].astype(str)
    if cleaned.empty:
        raise ValueError(f"{name} must not be empty")
    return cleaned


def predict_batch(
    model: BiGRUCategoryClassifier,
    vocab: dict[str, int],
    texts: Sequence[object],
    labels: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return probability matrix and predicted category names for a batch of resumes."""
    label_names = [str(label) for label in labels]
    if not texts:
        return np.empty((0, len(label_names)), dtype=np.float64), []

    resolved = resolve_device(device)
    dataset = ResumeSequenceDataset(texts, None, vocab, label_names, max_tokens=max_tokens)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_batch)
    _ensure_device(model, resolved)
    model.eval()

    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(
                batch["input_ids"].to(resolved),
                batch["lengths"].to(resolved),
            )
            probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
            rows.append(probs)

    matrix = np.vstack(rows).astype(np.float64)
    predictions = [label_names[int(idx)] for idx in matrix.argmax(axis=1)]
    return matrix, predictions


def evaluate_model(
    model: BiGRUCategoryClassifier,
    vocab: dict[str, int],
    frame: pd.DataFrame,
    labels: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> RNNEvaluation:
    """Evaluate a BiGRU classifier on a labelled DataFrame."""
    data = _validate_frame(frame, "evaluation frame")
    label_names = [str(label) for label in labels]
    probs, preds = predict_batch(
        model,
        vocab,
        data["text"].tolist(),
        label_names,
        max_tokens=max_tokens,
        batch_size=batch_size,
        device=device,
    )
    gold = data["label"].tolist()
    metrics = classification_metrics(gold, preds, label_names)
    return RNNEvaluation(metrics=metrics, probabilities=probs, predictions=preds, labels=gold)


def train_bigru(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    labels: Sequence[str],
    *,
    max_vocab: int = DEFAULT_MAX_VOCAB,
    min_freq: int = DEFAULT_MIN_FREQ,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.35,
    cell_type: str = "gru",
    bidirectional: bool | None = None,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-2,
    max_grad_norm: float = 1.0,
    patience: int = 5,
    use_class_weights: bool = True,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> BiGRUTrainingResult:
    """Train a plain RNN or BiGRU classifier and keep the best validation epoch."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")

    label_names = [str(label) for label in labels]
    if len(label_names) < 2 or len(set(label_names)) != len(label_names):
        raise ValueError("labels must contain at least two unique category names")

    train_data = _validate_frame(train, "train")
    val_data = _validate_frame(validation, "validation")

    set_seed(seed)
    resolved = resolve_device(device)
    vocab = build_vocab(train_data["text"].tolist(), max_vocab=max_vocab, min_freq=min_freq)

    train_dataset = ResumeSequenceDataset(
        train_data["text"].tolist(),
        train_data["label"].tolist(),
        vocab,
        label_names,
        max_tokens=max_tokens,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_batch,
    )

    model = BiGRUCategoryClassifier(
        vocab_size=len(vocab),
        num_classes=len(label_names),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        pad_id=PAD_ID,
        cell_type=cell_type,
        bidirectional=bidirectional,
    ).to(resolved)

    loss_weights = None
    if use_class_weights:
        weights = compute_class_weights(train_data["label"].tolist(), label_names)
        loss_weights = torch.tensor(weights, dtype=torch.float32, device=resolved)
    criterion = nn.CrossEntropyLoss(weight=loss_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_macro_f1 = -1.0
    best_validation: RNNEvaluation | None = None
    history: list[dict] = []
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(resolved)
            lengths = batch["lengths"].to(resolved)
            target = batch["labels"].to(resolved)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, lengths)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += float(loss.detach().cpu())

        scheduler.step()
        evaluation = evaluate_model(
            model,
            vocab,
            val_data,
            label_names,
            max_tokens=max_tokens,
            batch_size=max(batch_size, 32),
            device=resolved,
        )
        val_f1 = float(evaluation.metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "validation": {
                    "accuracy": evaluation.metrics["accuracy"],
                    "macro_f1": val_f1,
                    "weighted_f1": evaluation.metrics["weighted_f1"],
                },
            }
        )

        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            best_epoch = epoch
            best_validation = evaluation
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None or best_validation is None:
        raise RuntimeError("BiGRU training finished without recording a checkpoint")

    model.load_state_dict(best_state)
    return BiGRUTrainingResult(
        model=model,
        vocab=vocab,
        labels=label_names,
        max_tokens=max_tokens,
        best_epoch=best_epoch,
        best_validation=best_validation,
        history=history,
        train_rows=len(train_data),
        validation_rows=len(val_data),
        device=str(resolved),
    )


def predict_probabilities(
    model: BiGRUCategoryClassifier,
    vocab: dict[str, int],
    text: object,
    labels: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Return one probability per category for a single resume text."""
    matrix, _ = predict_batch(
        model,
        vocab,
        [text],
        labels,
        max_tokens=max_tokens,
        batch_size=1,
        device=device,
    )
    row = matrix[0].tolist()
    return {str(label): float(prob) for label, prob in zip(labels, row, strict=True)}


def predict_category(
    model: BiGRUCategoryClassifier,
    vocab: dict[str, int],
    text: object,
    labels: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    device: str | torch.device | None = None,
) -> tuple[str, float]:
    """Return the highest-probability category and its confidence."""
    probabilities = predict_probabilities(
        model, vocab, text, labels, max_tokens=max_tokens, device=device
    )
    return top_label(list(probabilities.values()), list(probabilities.keys()))


def save_model(
    model: BiGRUCategoryClassifier,
    vocab: dict[str, int],
    labels: Sequence[str],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    path: str | Path = DEFAULT_MODEL_DIR,
) -> Path:
    """Save BiGRU weights, vocabulary, and architecture config."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "weights.pt")
    save_vocab(vocab, path / "vocab.json")
    config = {
        **model.config,
        "labels": [str(label) for label in labels],
        "max_tokens": int(max_tokens),
    }
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def load_model(
    path: str | Path = DEFAULT_MODEL_DIR,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[BiGRUCategoryClassifier, dict[str, int], list[str], int]:
    """Load a saved BiGRU classifier, vocabulary, label order, and ``max_tokens``."""
    path = Path(path)
    config_path = path / "config.json"
    weights_path = path / "weights.pt"
    vocab_path = path / "vocab.json"
    if not (config_path.exists() and weights_path.exists() and vocab_path.exists()):
        raise FileNotFoundError(
            f"BiGRU model not found in {path}. Run `python scripts/train_category_rnn.py` first."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    vocab = load_vocab(vocab_path)
    labels = [str(label) for label in config["labels"]]
    if len(vocab) != int(config["vocab_size"]):
        raise ValueError(
            f"Vocabulary size mismatch in {path}: vocab.json has {len(vocab)}, "
            f"config.json has {config['vocab_size']}"
        )
    if len(labels) != int(config["num_classes"]):
        raise ValueError(
            f"Label count mismatch in {path}: labels has {len(labels)}, "
            f"config.json has {config['num_classes']}"
        )

    model = BiGRUCategoryClassifier(
        vocab_size=int(config["vocab_size"]),
        num_classes=int(config["num_classes"]),
        embed_dim=int(config["embed_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
        pad_id=int(config["pad_id"]),
        cell_type=str(config.get("cell_type", "gru")),
        bidirectional=bool(config.get("bidirectional", True)),
    )
    state = torch.load(weights_path, map_location=map_location, weights_only=True)
    model.load_state_dict(state)
    max_tokens = int(config.get("max_tokens", DEFAULT_MAX_TOKENS))
    return model, vocab, labels, max_tokens


def directory_size_bytes(path: str | Path) -> int:
    return sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())
