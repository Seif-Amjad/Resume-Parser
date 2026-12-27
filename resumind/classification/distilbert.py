"""Fine-tuned DistilBERT classifier for resume job categories."""

from __future__ import annotations

import contextlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from resumind.classification.chunking import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STRIDE,
    aggregate_chunk_probabilities,
    build_chunk_input_ids,
    compute_class_weights,
    top_label,
    validate_chunking,
)
from resumind.classification.data import clean_text
from resumind.classification.metrics import classification_metrics

BASE_MODEL_NAME = "distilbert-base-uncased"
MODEL_NAME = "distilbert_category"
DEFAULT_MODEL_DIR = Path("models") / MODEL_NAME
DEFAULT_MODEL_CARD_PATH = (
    Path(__file__).resolve().parent / "artifacts" / f"{MODEL_NAME}_model_card.json"
)
DEFAULT_VALIDATION_METRICS_PATH = (
    Path("reports/classification") / f"{MODEL_NAME}_validation.json"
)


class ResumeChunkDataset(Dataset):
    """A dataset of token windows, remembering which resume each window came from."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | None,
        tokenizer,
        label_order: Sequence[str],
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
        stride: int = DEFAULT_STRIDE,
    ) -> None:
        if isinstance(texts, str):
            raise TypeError("texts must be a sequence of strings, not one string")
        if labels is not None and len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")

        validate_chunking(max_length, stride)
        self.label_order = [str(label) for label in label_order]
        if not self.label_order:
            raise ValueError("label_order must not be empty")

        label_to_id = {label: index for index, label in enumerate(self.label_order)}
        if labels is not None:
            unknown = sorted({str(label) for label in labels} - set(label_to_id))
            if unknown:
                raise ValueError(f"Labels missing from label_order: {unknown}")

        self.resume_count = len(texts)
        self.resume_labels = [str(label) for label in labels] if labels is not None else None
        self.examples: list[dict[str, torch.Tensor]] = []
        self.resume_indices: list[int] = []
        self.chunk_labels: list[int] = []

        texts = [str(text) for text in texts]
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )

        cls_token_id = tokenizer.cls_token_id
        sep_token_id = tokenizer.sep_token_id
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        if cls_token_id is None or sep_token_id is None:
            raise ValueError("Tokenizer must define cls_token_id and sep_token_id")

        for resume_index, token_ids in enumerate(encoded["input_ids"]):
            chunks = build_chunk_input_ids(
                token_ids,
                cls_token_id=cls_token_id,
                sep_token_id=sep_token_id,
                pad_token_id=pad_token_id,
                max_length=max_length,
                stride=stride,
            )
            for chunk in chunks:
                self.examples.append(
                    {
                        "input_ids": torch.tensor(chunk["input_ids"], dtype=torch.long),
                        "attention_mask": torch.tensor(
                            chunk["attention_mask"],
                            dtype=torch.long,
                        ),
                    }
                )
                self.resume_indices.append(resume_index)
                if labels is not None:
                    self.chunk_labels.append(label_to_id[str(labels[resume_index])])

        self.chunk_count = len(self.examples)
        if self.chunk_count == 0:
            raise ValueError("No chunks were produced")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": self.examples[index]["input_ids"],
            "attention_mask": self.examples[index]["attention_mask"],
            "resume_index": torch.tensor(self.resume_indices[index], dtype=torch.long),
        }
        if self.resume_labels is not None:
            item["labels"] = torch.tensor(self.chunk_labels[index], dtype=torch.long)
        return item


@dataclass
class ResumeEvaluation:
    """Resume-level predictions and metrics for one labelled split."""

    metrics: dict
    probabilities: np.ndarray
    predictions: list[str]
    labels: list[str]


@dataclass
class DistilBertTrainingResult:
    """The best trained model plus its validation history."""

    model: AutoModelForSequenceClassification
    tokenizer: object
    labels: list[str]
    best_epoch: int
    best_validation: ResumeEvaluation
    history: list[dict]
    train_rows: int
    train_chunks: int
    validation_rows: int
    validation_chunks: int
    device: str
    used_fp16: bool


def set_seed(seed: int) -> None:
    """Make Python, NumPy and PyTorch runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Use the requested device, or CUDA when it is available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _ensure_device(model: nn.Module, device: torch.device) -> None:
    """Move ``model`` only when its parameters are not already on ``device``."""
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device != device:
        model.to(device)


def _validate_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    cleaned = frame[["text", "label"]].copy()
    cleaned["text"] = cleaned["text"].astype(str)
    cleaned["label"] = cleaned["label"].astype(str)
    if cleaned.empty:
        raise ValueError(f"{name} must not be empty")
    return cleaned.reset_index(drop=True)


def _validate_labels(labels: Sequence[str]) -> list[str]:
    ordered = [str(label) for label in labels]
    if len(ordered) < 2:
        raise ValueError("At least two labels are required")
    if len(set(ordered)) != len(ordered):
        raise ValueError("labels must not contain duplicates")
    return ordered


def _build_model_and_tokenizer(
    labels: Sequence[str],
    model_name: str,
) -> tuple[AutoModelForSequenceClassification, object]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    id2label = {index: label for index, label in enumerate(labels)}
    label2id = {label: index for index, label in enumerate(labels)}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    return model, tokenizer


def _make_loader(
    dataset: ResumeChunkDataset,
    *,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )


def evaluate_resume_level(
    model: AutoModelForSequenceClassification,
    dataset: ResumeChunkDataset,
    labels: Sequence[str],
    *,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> ResumeEvaluation:
    """Average chunk probabilities per resume, then score the whole resumes."""
    if dataset.resume_labels is None:
        raise ValueError("The dataset has no resume labels")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    label_names = [str(label) for label in labels]
    if len(label_names) != len(dataset.label_order):
        raise ValueError("labels must match the dataset label order")

    resolved = resolve_device(device)
    model.to(resolved)
    model.eval()
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False, device=resolved)

    totals = np.zeros((dataset.resume_count, len(label_names)), dtype=np.float64)
    counts = np.zeros(dataset.resume_count, dtype=np.float64)

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(resolved, non_blocking=True)
            attention_mask = batch["attention_mask"].to(resolved, non_blocking=True)
            resume_indices = batch["resume_index"].cpu().numpy()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probabilities = torch.softmax(logits, dim=-1).float().cpu().numpy()
            np.add.at(totals, resume_indices, probabilities)
            np.add.at(counts, resume_indices, 1.0)

    if np.any(counts == 0):
        raise ValueError("At least one resume produced no chunks")

    averaged = totals / counts[:, None]
    predicted_indices = averaged.argmax(axis=1)
    predictions = [label_names[int(index)] for index in predicted_indices]
    metrics = classification_metrics(dataset.resume_labels, predictions, label_names)
    return ResumeEvaluation(
        metrics=metrics,
        probabilities=averaged,
        predictions=predictions,
        labels=dataset.resume_labels,
    )


def train_distilbert(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    labels: Sequence[str],
    *,
    model_name: str = BASE_MODEL_NAME,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    epochs: int = 3,
    batch_size: int = 8,
    eval_batch_size: int | None = None,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    use_class_weights: bool = True,
    fp16: bool | None = None,
    patience: int = 1,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> DistilBertTrainingResult:
    """Fine-tune DistilBERT on resume chunks and select the best validation epoch."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must be between 0 and 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    validate_chunking(max_length, stride)

    label_names = _validate_labels(labels)
    training_data = _validate_frame(train, "train")
    validation_data = _validate_frame(validation, "validation")
    unknown_train = sorted(set(training_data["label"]) - set(label_names))
    unknown_validation = sorted(set(validation_data["label"]) - set(label_names))
    if unknown_train or unknown_validation:
        raise ValueError(
            f"Rows use labels outside label_order: train={unknown_train}, "
            f"validation={unknown_validation}"
        )

    set_seed(seed)
    resolved = resolve_device(device)
    model, tokenizer = _build_model_and_tokenizer(label_names, model_name)
    model.to(resolved)

    train_dataset = ResumeChunkDataset(
        training_data["text"].tolist(),
        training_data["label"].tolist(),
        tokenizer,
        label_names,
        max_length=max_length,
        stride=stride,
    )
    validation_dataset = ResumeChunkDataset(
        validation_data["text"].tolist(),
        validation_data["label"].tolist(),
        tokenizer,
        label_names,
        max_length=max_length,
        stride=stride,
    )
    eval_batch_size = eval_batch_size or batch_size

    loss_weight = None
    if use_class_weights:
        chunk_label_names = [
            label_names[index] for index in train_dataset.chunk_labels
        ]
        weights = compute_class_weights(chunk_label_names, label_names)
        loss_weight = torch.tensor(weights, dtype=torch.float32, device=resolved)
    loss_function = nn.CrossEntropyLoss(weight=loss_weight)

    loader = _make_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        device=resolved,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    total_steps = max(1, len(loader) * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_amp = (
        resolved.type == "cuda"
        if fp16 is None
        else bool(fp16 and resolved.type == "cuda")
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_macro_f1 = -1.0
    best_validation: ResumeEvaluation | None = None
    history: list[dict] = []
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in loader:
            input_ids = batch["input_ids"].to(resolved, non_blocking=True)
            attention_mask = batch["attention_mask"].to(resolved, non_blocking=True)
            target = batch["labels"].to(resolved, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            amp_context = (
                torch.amp.autocast("cuda", enabled=True)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_context:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_function(logits, target)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach().cpu())

        evaluation = evaluate_resume_level(
            model,
            validation_dataset,
            label_names,
            batch_size=eval_batch_size,
            device=resolved,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(loader),
                "validation": {
                    "accuracy": evaluation.metrics["accuracy"],
                    "macro_f1": evaluation.metrics["macro_f1"],
                    "weighted_f1": evaluation.metrics["weighted_f1"],
                },
            }
        )

        if evaluation.metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = evaluation.metrics["macro_f1"]
            best_epoch = epoch
            best_validation = evaluation
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None or best_validation is None:
        raise RuntimeError("Training finished without a validation improvement")

    model.load_state_dict(best_state)
    return DistilBertTrainingResult(
        model=model,
        tokenizer=tokenizer,
        labels=label_names,
        best_epoch=best_epoch,
        best_validation=best_validation,
        history=history,
        train_rows=len(training_data),
        train_chunks=train_dataset.chunk_count,
        validation_rows=len(validation_data),
        validation_chunks=validation_dataset.chunk_count,
        device=str(resolved),
        used_fp16=use_amp,
    )


def predict_batch(
    model: AutoModelForSequenceClassification,
    tokenizer,
    texts: Sequence[object],
    labels: Sequence[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    batch_size: int = 16,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return averaged resume-level probability rows and predicted labels."""
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not one string")
    label_names = _validate_labels(labels)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    cleaned_texts = [clean_text(text) for text in texts]
    if not cleaned_texts:
        return np.empty((0, len(label_names)), dtype=np.float64), []

    resolved = resolve_device(device)
    dataset = ResumeChunkDataset(
        cleaned_texts,
        None,
        tokenizer,
        label_names,
        max_length=max_length,
        stride=stride,
    )
    _ensure_device(model, resolved)
    model.eval()
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False, device=resolved)

    totals = np.zeros((dataset.resume_count, len(label_names)), dtype=np.float64)
    counts = np.zeros(dataset.resume_count, dtype=np.float64)

    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(resolved, non_blocking=True)
            attention_mask = batch["attention_mask"].to(resolved, non_blocking=True)
            resume_indices = batch["resume_index"].cpu().numpy()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probabilities = torch.softmax(logits, dim=-1).float().cpu().numpy()
            np.add.at(totals, resume_indices, probabilities)
            np.add.at(counts, resume_indices, 1.0)

    if np.any(counts == 0):
        raise ValueError("At least one resume produced no chunks")

    averaged = totals / counts[:, None]
    predictions = [label_names[int(index)] for index in averaged.argmax(axis=1)]
    return averaged, predictions


def predict_probabilities(
    model: AutoModelForSequenceClassification,
    tokenizer,
    text: object,
    labels: Sequence[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Return one averaged probability per category for a single resume."""
    label_names = _validate_labels(labels)
    resolved = resolve_device(device)
    dataset = ResumeChunkDataset(
        [clean_text(text)],
        None,
        tokenizer,
        label_names,
        max_length=max_length,
        stride=stride,
    )
    _ensure_device(model, resolved)
    model.eval()
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False, device=resolved)

    chunk_probabilities: list[list[float]] = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(resolved, non_blocking=True)
            attention_mask = batch["attention_mask"].to(resolved, non_blocking=True)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probabilities = torch.softmax(logits, dim=-1).float().cpu().tolist()
            chunk_probabilities.extend(probabilities)

    averaged = aggregate_chunk_probabilities(chunk_probabilities)
    return {
        label: probability
        for label, probability in zip(label_names, averaged, strict=True)
    }


def predict_category(
    model: AutoModelForSequenceClassification,
    tokenizer,
    text: object,
    labels: Sequence[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    device: str | torch.device | None = None,
) -> tuple[str, float]:
    """Return the most likely category and its averaged confidence."""
    probabilities = predict_probabilities(
        model,
        tokenizer,
        text,
        labels,
        max_length=max_length,
        stride=stride,
        device=device,
    )
    return top_label(list(probabilities.values()), list(probabilities.keys()))


def save_model(
    model: AutoModelForSequenceClassification,
    tokenizer,
    labels: Sequence[str],
    path: str | Path = DEFAULT_MODEL_DIR,
) -> Path:
    """Save model weights, tokenizer files and the label order."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    payload = {"labels": [str(label) for label in labels]}
    (path / "labels.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_model(
    path: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[AutoModelForSequenceClassification, object, list[str]]:
    """Load a saved DistilBERT classifier and its label order."""
    path = Path(path)
    labels_path = path / "labels.json"
    if not path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run `python scripts/train_category_distilbert.py` first."
        )

    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = [str(label) for label in payload["labels"]]
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    if int(model.config.num_labels) != len(labels):
        raise ValueError(
            f"Label count mismatch in {path}: labels.json has {len(labels)}, "
            f"model config has {model.config.num_labels}"
        )
    id2label = getattr(model.config, "id2label", None)
    if isinstance(id2label, dict) and len(id2label) == len(labels):
        config_labels = [str(id2label[index]) for index in range(len(labels))]
        if config_labels != labels and not all(
            name.startswith("LABEL_") for name in config_labels
        ):
            raise ValueError(
                f"Label order mismatch between {labels_path} and model config id2label"
            )
    return model, tokenizer, labels


def directory_size_bytes(path: str | Path) -> int:
    """Return the total size of all files under a directory."""
    return sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())
