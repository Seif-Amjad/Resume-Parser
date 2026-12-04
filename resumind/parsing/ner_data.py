"""Clean the DataTurks resume NER export and turn it into BIO-tagged records.

Dataset: "Entity Recognition in Resumes" (DataTurks), 220 exported resumes
and 10 entity labels. Duplicate resumes are removed by whitespace-normalised
text. DataTurks stores character spans with an inclusive ``end`` offset,
while Python slices use an exclusive ``end``. Spans are trimmed and
``UNKNOWN`` labels are dropped. Overlaps are resolved longest-first, except
that non-``SKILL`` entities win over overlapping ``SKILL`` spans, because
DataTurks skill spans are often paragraph-long and Resumind also extracts
skills with ``skills.py``.

``PHONE`` is not in this dataset: the parser finds phones with a regex.
The 80/10/10 split is stratified by each resume's rarest entity label so
rare labels such as ``YEARS_EXPERIENCE`` appear in all three splits.
"""

import hashlib
import html
import json
import random
import re
from pathlib import Path

DATASET_NAME = "Entity Recognition in Resumes (DataTurks)"

# DataTurks label -> our label. Anything else (UNKNOWN, empty lists) is dropped.
DATATURKS_LABEL_MAP = {
    "Name": "NAME",
    "Email Address": "EMAIL",
    "Location": "LOCATION",
    "Designation": "DESIGNATION",
    "Companies worked at": "COMPANY",
    "College Name": "COLLEGE",
    "Degree": "DEGREE",
    "Graduation Year": "GRADUATION_YEAR",
    "Skills": "SKILL",
    "Years of Experience": "YEARS_EXPERIENCE",
}

ENTITY_LABELS = sorted(set(DATATURKS_LABEL_MAP.values()))

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def make_bio_labels():
    """Return "O" followed by B-/I- tags for every entity label, in sorted order."""
    labels = ["O"]
    for label in ENTITY_LABELS:
        labels.append("B-" + label)
        labels.append("I-" + label)
    return labels


BIO_LABELS = make_bio_labels()


def file_sha256(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def whitespace_key(text):
    """Collapse whitespace so duplicate resumes match even with different spacing."""
    return " ".join(text.split())


def map_label(raw_labels):
    """Return the first mapped label, or None for UNKNOWN / empty / unmapped labels."""
    for raw_label in raw_labels:
        if raw_label in DATATURKS_LABEL_MAP:
            return DATATURKS_LABEL_MAP[raw_label]
    return None


def clean_point(text, point):
    """Convert one DataTurks point to a trimmed, exclusive character span."""
    start = point["start"]
    # DataTurks end is inclusive; clamp it because a few points run past the text.
    end = min(point["end"] + 1, len(text))
    if not 0 <= start < end <= len(text):
        return None

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None

    return {"text": text[start:end], "start": start, "end": end}


def span_priority(span):
    """Sort key: non-SKILL first, then longest, earlier start, alphabetical label."""
    skill_rank = 1 if span["label"] == "SKILL" else 0
    length = span["end"] - span["start"]
    return (skill_rank, -length, span["start"], span["label"])


def start_key(span):
    return span["start"]


def overlaps(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def resolve_overlaps(spans):
    """Keep the highest-priority span from each overlapping group.

    Returns (kept, dropped). Each dropped item is (span, kept_span) so the
    caller can report which label swallowed which.
    """
    ordered = sorted(spans, key=span_priority)
    kept = []
    dropped = []
    for span in ordered:
        clash = None
        for other in kept:
            if overlaps(span, other):
                clash = other
                break
        if clash is None:
            kept.append(span)
        else:
            dropped.append((span, clash))
    kept.sort(key=start_key)
    return kept, dropped


def load_dataturks(path):
    """Load a DataTurks JSONL export and return (records, stats)."""
    records = []
    seen_texts = set()
    stats = {
        "documents": 0,
        "annotation_points": 0,
        "entities": 0,
        "duplicate_documents_dropped": 0,
        "unknown_spans_dropped": 0,
        "empty_spans_dropped": 0,
        "overlapping_spans_dropped": 0,
        "overlapping_spans_dropped_by_label": {},
    }

    with open(path, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            raw = json.loads(line)
            # The export's offsets count "&amp;" as one character, so unescape first.
            text = html.unescape(raw["content"])

            key = whitespace_key(text)
            if key in seen_texts:
                stats["duplicate_documents_dropped"] += 1
                continue
            seen_texts.add(key)

            spans = []
            for annotation in raw.get("annotation") or []:
                label = map_label(annotation.get("label") or [])
                for point in annotation.get("points") or []:
                    stats["annotation_points"] += 1
                    if label is None:
                        stats["unknown_spans_dropped"] += 1
                        continue
                    span = clean_point(text, point)
                    if span is None:
                        stats["empty_spans_dropped"] += 1
                        continue
                    span["label"] = label
                    spans.append(span)

            kept, dropped = resolve_overlaps(spans)
            stats["overlapping_spans_dropped"] += len(dropped)
            for span, _ in dropped:
                label = span["label"]
                by_label = stats["overlapping_spans_dropped_by_label"]
                by_label[label] = by_label.get(label, 0) + 1
            records.append(
                {
                    "id": f"resume-{len(records):04d}",
                    "text": text,
                    "entities": kept,
                }
            )

    stats["documents"] = len(records)
    stats["entities"] = 0
    for record in records:
        stats["entities"] += len(record["entities"])
    stats["overlapping_spans_dropped_by_label"] = dict(
        sorted(stats["overlapping_spans_dropped_by_label"].items())
    )
    return records, stats


def tokenize_with_spans(text):
    """Split text into (token, start, end) triples that index into text."""
    tokens = []
    for match in TOKEN_RE.finditer(text):
        tokens.append((match.group(), match.start(), match.end()))
    return tokens


def fix_orphan_i_tags(tags):
    """Turn an I-X that does not follow X into B-X, so every BIO sequence is valid."""
    for index, tag in enumerate(tags):
        if not tag.startswith("I-"):
            continue
        label = tag[2:]
        previous = "O"
        if index > 0:
            previous = tags[index - 1]
        if previous not in ("B-" + label, "I-" + label):
            tags[index] = "B-" + label


def spans_to_bio(text, spans):
    """Tag the tokens of text with BIO labels for the given character spans."""
    tokens = tokenize_with_spans(text)
    tags = ["O"] * len(tokens)
    ordered = sorted(spans, key=start_key)

    token_index = 0
    for span in ordered:
        while token_index < len(tokens) and tokens[token_index][2] <= span["start"]:
            token_index += 1

        first = True
        index = token_index
        while index < len(tokens) and tokens[index][1] < span["end"]:
            if tags[index] == "O":
                if first:
                    tags[index] = "B-" + span["label"]
                    first = False
                else:
                    tags[index] = "I-" + span["label"]
            index += 1

    fix_orphan_i_tags(tags)
    return tags


def document_labels(record):
    """Return the set of entity labels that appear in one record."""
    labels = set()
    for entity in record["entities"]:
        labels.add(entity["label"])
    return labels


def label_document_frequency(records):
    """Count in how many records each entity label appears."""
    counts = {}
    for record in records:
        for label in document_labels(record):
            counts[label] = counts.get(label, 0) + 1
    return counts


def rarest_label(record, frequencies):
    """Return the record's rarest entity label (alphabetical on ties), or NONE."""
    labels = sorted(document_labels(record))
    if not labels:
        return "NONE"

    rarest = labels[0]
    for label in labels[1:]:
        if frequencies[label] < frequencies[rarest]:
            rarest = label
    return rarest


def split_counts(n, train_ratio, val_ratio):
    """Return how many of a stratum's n records go to train, validation and test."""
    if n == 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1

    # At least one record for validation and test, so rare labels are seen everywhere.
    n_val = max(1, round(n * val_ratio))
    n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def stratified_split(records, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split record indices 80/10/10, stratified by each record's rarest entity label."""
    frequencies = label_document_frequency(records)

    strata = {}
    for index, record in enumerate(records):
        key = rarest_label(record, frequencies)
        if key not in strata:
            strata[key] = []
        strata[key].append(index)

    rng = random.Random(seed)
    train_indices = []
    val_indices = []
    test_indices = []
    for key in sorted(strata):
        indices = strata[key]
        rng.shuffle(indices)

        n_train, n_val, n_test = split_counts(len(indices), train_ratio, val_ratio)
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:n_train + n_val + n_test])

    return sorted(train_indices), sorted(val_indices), sorted(test_indices)


def pick_records(records, indices):
    """Return the records at the given indices, in that order."""
    chosen = []
    for index in indices:
        chosen.append(records[index])
    return chosen


def save_ner_splits(train_indices, val_indices, test_indices, split_file, seed, dataset_sha256=None):
    """Save the split indices so everyone uses the same resumes."""
    info = {"dataset": DATASET_NAME}
    if dataset_sha256 is not None:
        info["dataset_sha256"] = dataset_sha256
    info["seed"] = seed
    info["method"] = "rarest-entity stratification, 80/10/10"
    info["train_indices"] = sorted(train_indices)
    info["val_indices"] = sorted(val_indices)
    info["test_indices"] = sorted(test_indices)
    split_file = Path(split_file)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def load_or_make_ner_splits(records, split_file, seed=42, dataset_sha256=None):
    """Return (train, val, test) records, using saved indices when split_file exists."""
    split_file = Path(split_file)
    if split_file.exists():
        info = json.loads(split_file.read_text(encoding="utf-8"))
        saved_sha256 = info.get("dataset_sha256")
        if saved_sha256 is not None and dataset_sha256 is not None and saved_sha256 != dataset_sha256:
            raise ValueError(
                "The raw NER dataset file does not match the saved split. "
                f"Delete {split_file} and run this script again."
            )
        return (
            pick_records(records, info["train_indices"]),
            pick_records(records, info["val_indices"]),
            pick_records(records, info["test_indices"]),
        )

    train_indices, val_indices, test_indices = stratified_split(records, seed=seed)
    save_ner_splits(train_indices, val_indices, test_indices, split_file, seed, dataset_sha256)
    return (
        pick_records(records, train_indices),
        pick_records(records, val_indices),
        pick_records(records, test_indices),
    )
