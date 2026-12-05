"""DistilBERT NER inference with overlapping sliding windows.

Resumes average well over 512 subword tokens, so a single truncated pass
would lose half the text. Instead each document is split into overlapping
windows (``MAX_LENGTH`` tokens, ``STRIDE`` tokens of overlap), the model
predicts a BIO tag distribution for every window, and the logits for each
word are averaged over the windows that contain it.

The tokenizer is cased on purpose: ``distilbert-base-cased`` keeps the
capital letters that separate names, companies, locations and degrees from
ordinary words.

``torch`` and ``transformers`` are imported inside the functions that need
them, so the pure alignment and merging helpers work in the light CI
environment.
"""

import numpy as np

from resumind.parsing.ner_data import (
    BIO_LABELS,
    fix_orphan_i_tags,
    tokenize_with_spans,
)
from resumind.parsing.ner_metrics import extract_bio_spans
from resumind.schema import Entity

BASE_MODEL = "distilbert-base-cased"
DEFAULT_MODEL_DIR = "models/ner"
MAX_LENGTH = 512
STRIDE = 128
IGNORE_INDEX = -100


def make_label_maps():
    """Label -> id and id -> label, in the fixed BIO_LABELS order."""
    label_to_id = {}
    id_to_label = {}
    for index, label in enumerate(BIO_LABELS):
        label_to_id[label] = index
        id_to_label[index] = label
    return label_to_id, id_to_label


LABEL_TO_ID, ID_TO_LABEL = make_label_maps()


def align_labels_to_word_ids(word_ids, tag_ids):
    """One label per subword: the word's tag on its first subword, -100 elsewhere.

    ``word_ids`` comes from the tokenizer (None for special tokens). Only the
    first subword of each word carries the label, so WordPiece continuations
    and special tokens are ignored by the loss.
    """
    labels = []
    previous_word_id = None
    for word_id in word_ids:
        if word_id is None:
            labels.append(IGNORE_INDEX)
        elif word_id != previous_word_id:
            labels.append(tag_ids[word_id])
        else:
            labels.append(IGNORE_INDEX)
        previous_word_id = word_id
    return labels


def merge_window_logits(window_logits, window_word_ids, num_words):
    """Average the logits of each word over the windows that contain it.

    Only the first subword of a word is scored in each window, matching
    ``align_labels_to_word_ids``. Returns a ``(num_words, len(BIO_LABELS))``
    array; a word that no window covered is forced to ``O``.
    """
    totals = np.zeros((num_words, len(BIO_LABELS)))
    counts = np.zeros(num_words)

    for logits, word_ids in zip(window_logits, window_word_ids):
        previous_word_id = None
        for position in range(len(word_ids)):
            word_id = word_ids[position]
            if word_id is not None and word_id != previous_word_id:
                totals[word_id] += logits[position]
                counts[word_id] += 1
            previous_word_id = word_id

    merged = np.zeros((num_words, len(BIO_LABELS)))
    o_index = LABEL_TO_ID["O"]
    for word_index in range(num_words):
        if counts[word_index] == 0:
            merged[word_index, o_index] = 1.0
        else:
            merged[word_index] = totals[word_index] / counts[word_index]
    return merged


def logits_to_bio_tags(word_logits):
    """The most likely BIO tag for every word, with orphan ``I-`` tags repaired."""
    tags = []
    for row in word_logits:
        tags.append(ID_TO_LABEL[int(np.argmax(row))])
    fix_orphan_i_tags(tags)
    return tags


def start_key(entity):
    """Sort key: entities by their character start."""
    return entity.start


def bio_tags_to_entities(text, token_spans, tags, source="ner"):
    """Turn BIO tags over tokens back into character-offset entities.

    ``token_spans`` holds the (start, end) character span of each token in
    ``text``, so an entity can cover several tokens and still give an exact
    slice of the original text.
    """
    entities = []
    for label, start_index, end_index in extract_bio_spans(tags):
        char_start = token_spans[start_index][0]
        char_end = token_spans[end_index - 1][1]
        entities.append(
            Entity(
                text=text[char_start:char_end],
                label=label,
                start=char_start,
                end=char_end,
                source=source,
            )
        )
    entities.sort(key=start_key)
    return entities


def load_ner_model(name_or_path=BASE_MODEL):
    """Tokenizer and token-classification model with our BIO label head.

    For the base model the head is new; for a saved fine-tuned model (such as
    ``models/ner``) the trained head is loaded instead.
    """
    # Imported here so that importing this module (and CI) does not need torch.
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        name_or_path,
        num_labels=len(BIO_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )
    return tokenizer, model


def encode_document_windows(tokenizer, tokens, tags=None, max_length=MAX_LENGTH, stride=STRIDE):
    """Tokenize one document into overlapping windows.

    Returns one dict per window with ``input_ids``, ``attention_mask``,
    ``word_ids`` and, when ``tags`` are given (BIO label strings), ``labels``.
    """
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_token_type_ids=False,
    )

    windows = []
    tag_ids = None
    if tags is not None:
        tag_ids = []
        for tag in tags:
            tag_ids.append(LABEL_TO_ID[tag])

    for index in range(len(encoding["input_ids"])):
        word_ids = encoding.word_ids(index)
        window = {
            "input_ids": encoding["input_ids"][index],
            "attention_mask": encoding["attention_mask"][index],
            "word_ids": word_ids,
        }
        if tag_ids is not None:
            window["labels"] = align_labels_to_word_ids(word_ids, tag_ids)
        windows.append(window)
    return windows


def collate_windows(windows, pad_token_id):
    """Pad windows to one length and stack them as PyTorch tensors.

    ``input_ids`` are padded with ``pad_token_id``, ``attention_mask`` with 0
    and labels (when present) with ``IGNORE_INDEX``.
    """
    import torch

    max_length = 0
    for window in windows:
        max_length = max(max_length, len(window["input_ids"]))

    has_labels = "labels" in windows[0]
    input_ids = []
    attention_mask = []
    labels = []
    for window in windows:
        padding = max_length - len(window["input_ids"])
        input_ids.append(window["input_ids"] + [pad_token_id] * padding)
        attention_mask.append(window["attention_mask"] + [0] * padding)
        if has_labels:
            labels.append(window["labels"] + [IGNORE_INDEX] * padding)

    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }
    if has_labels:
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
    return batch


def predict_tags(model, tokenizer, tokens, max_length=MAX_LENGTH, stride=STRIDE, batch_size=16):
    """One BIO tag per input token, averaging logits over sliding windows."""
    import torch

    if not tokens:
        return []

    windows = encode_document_windows(tokenizer, tokens, max_length=max_length, stride=stride)
    model.eval()
    device = next(model.parameters()).device

    window_logits = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch_windows = windows[start:start + batch_size]
            batch = collate_windows(batch_windows, tokenizer.pad_token_id)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            for row in logits.cpu().numpy():
                window_logits.append(row)

    window_word_ids = []
    for window in windows:
        window_word_ids.append(window["word_ids"])

    merged = merge_window_logits(window_logits, window_word_ids, len(tokens))
    return logits_to_bio_tags(merged)


def predict_entities(text, model, tokenizer, max_length=MAX_LENGTH, stride=STRIDE, batch_size=16):
    """Entities found in text by the NER model."""
    tokens = []
    token_spans = []
    for token, start, end in tokenize_with_spans(text):
        tokens.append(token)
        token_spans.append((start, end))

    tags = predict_tags(
        model,
        tokenizer,
        tokens,
        max_length=max_length,
        stride=stride,
        batch_size=batch_size,
    )
    return bio_tags_to_entities(text, token_spans, tags)
