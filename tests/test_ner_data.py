"""Tests for the DataTurks NER cleaning, BIO conversion and splits.

Every test builds its own small export in memory or tmp_path, so CI runs
without the Kaggle file.
"""

import hashlib
import json

import pytest

from resumind.parsing.ner_data import (
    BIO_LABELS,
    DATATURKS_LABEL_MAP,
    file_sha256,
    load_dataturks,
    load_or_make_ner_splits,
    resolve_overlaps,
    spans_to_bio,
    stratified_split,
    tokenize_with_spans,
)


def write_dataturks(path, records):
    lines = []
    for record in records:
        lines.append(json.dumps(record))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_annotation(label, start, end, text):
    return {"label": [label], "points": [{"start": start, "end": end, "text": text}]}


# --- loading and cleaning ------------------------------------------------------


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "data.json"
    path.write_bytes(b"resumind-ner")

    assert file_sha256(path) == hashlib.sha256(b"resumind-ner").hexdigest()


def test_inclusive_end_and_whitespace_are_trimmed(tmp_path):
    content = "  Ali Khan  \nEmail: ali@example.com"
    record = {
        "content": content,
        "annotation": [make_annotation("Name", 0, 11, "  Ali Khan  ")],
    }
    path = tmp_path / "data.json"
    path.write_text("\n" + json.dumps(record) + "\n\n", encoding="utf-8")

    records, stats = load_dataturks(path)

    assert stats["documents"] == 1
    entity = records[0]["entities"][0]
    assert entity["start"] == 2
    assert entity["end"] == 10
    assert entity["text"] == "Ali Khan"
    assert content[entity["start"]:entity["end"]] == entity["text"]


def test_end_past_the_text_is_clamped(tmp_path):
    record = {
        "content": "Ali",
        "annotation": [make_annotation("Name", 0, 99, "Ali")],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, _ = load_dataturks(path)

    entity = records[0]["entities"][0]
    assert entity["start"] == 0
    assert entity["end"] == 3


def test_unknown_and_empty_labels_are_dropped(tmp_path):
    record = {
        "content": "Ali Khan",
        "annotation": [
            make_annotation("Name", 0, 7, "Ali Khan"),
            make_annotation("UNKNOWN", 0, 2, "Ali"),
            {"label": [], "points": [{"start": 4, "end": 7, "text": "Khan"}]},
        ],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, stats = load_dataturks(path)

    assert len(records[0]["entities"]) == 1
    assert records[0]["entities"][0]["label"] == "NAME"
    assert stats["annotation_points"] == 3
    assert stats["unknown_spans_dropped"] == 2


def test_duplicate_resumes_are_dropped(tmp_path):
    first = {
        "content": "Ali Khan\nSoftware Engineer",
        "annotation": [make_annotation("Name", 0, 7, "Ali Khan")],
    }
    duplicate = {
        "content": "Ali   Khan\nSoftware   Engineer",
        "annotation": [make_annotation("Name", 0, 9, "Ali   Khan")],
    }
    other = {"content": "Different resume", "annotation": []}
    path = tmp_path / "data.json"
    write_dataturks(path, [first, duplicate, other])

    records, stats = load_dataturks(path)

    assert stats["documents"] == 2
    assert stats["duplicate_documents_dropped"] == 1
    assert [record["text"] for record in records] == [
        "Ali Khan\nSoftware Engineer",
        "Different resume",
    ]


def test_whitespace_only_span_is_dropped(tmp_path):
    record = {
        "content": "Ali   Khan",
        "annotation": [make_annotation("Name", 3, 5, "   ")],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, stats = load_dataturks(path)

    assert records[0]["entities"] == []
    assert stats["empty_spans_dropped"] == 1


def test_html_entities_are_unescaped_before_slicing(tmp_path):
    # The export's offsets count "&amp;" as one character, like the point text.
    record = {
        "content": "R&amp;D Team",
        "annotation": [make_annotation("Designation", 0, 7, "R&D Team")],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, _ = load_dataturks(path)

    entity = records[0]["entities"][0]
    assert records[0]["text"] == "R&D Team"
    assert entity["text"] == "R&D Team"
    assert records[0]["text"][entity["start"]:entity["end"]] == entity["text"]


def test_longest_span_wins_overlap(tmp_path):
    content = "Java Developer at Acme"
    record = {
        "content": content,
        "annotation": [
            make_annotation("Designation", 0, 13, "Java Developer"),
            make_annotation("Skills", 5, 13, "Developer"),
        ],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, stats = load_dataturks(path)

    entities = records[0]["entities"]
    assert len(entities) == 1
    assert entities[0]["text"] == "Java Developer"
    assert entities[0]["label"] == "DESIGNATION"
    assert stats["overlapping_spans_dropped"] == 1
    assert stats["overlapping_spans_dropped_by_label"] == {"SKILL": 1}


def test_company_wins_over_a_longer_skill_span():
    text = "Python, Java, SQL, Acme Corp"
    skill = {"text": text, "start": 0, "end": len(text), "label": "SKILL"}
    company_start = text.index("Acme Corp")
    company = {
        "text": "Acme Corp",
        "start": company_start,
        "end": company_start + len("Acme Corp"),
        "label": "COMPANY",
    }

    kept, dropped = resolve_overlaps([skill, company])

    assert kept == [company]
    assert dropped == [(skill, company)]


def test_overlapping_spans_are_counted_by_dropped_label(tmp_path):
    content = "Java Developer at Acme"
    record = {
        "content": content,
        "annotation": [
            make_annotation("Designation", 0, 13, "Java Developer"),
            make_annotation("Skills", 5, 13, "Developer"),
            make_annotation("Companies worked at", 0, 3, "Java"),
        ],
    }
    path = tmp_path / "data.json"
    write_dataturks(path, [record])

    records, stats = load_dataturks(path)

    assert len(records[0]["entities"]) == 1
    assert stats["overlapping_spans_dropped"] == 2
    assert stats["overlapping_spans_dropped_by_label"] == {"COMPANY": 1, "SKILL": 1}
    assert list(stats["overlapping_spans_dropped_by_label"]) == ["COMPANY", "SKILL"]


# --- BIO conversion ------------------------------------------------------------


def test_bio_labels_are_deterministic():
    assert len(DATATURKS_LABEL_MAP) == 10
    assert len(BIO_LABELS) == 21
    assert BIO_LABELS[0] == "O"
    assert BIO_LABELS[1:3] == ["B-COLLEGE", "I-COLLEGE"]
    assert len(set(BIO_LABELS)) == 21


def test_bio_tags_cover_multi_token_entities_without_orphan_i():
    text = "Ali Khan works at Acme Corp in Dubai"
    spans = [
        {"start": 0, "end": 8, "label": "NAME"},
        {"start": 18, "end": 27, "label": "COMPANY"},
        {"start": 31, "end": 36, "label": "LOCATION"},
    ]

    tokens = tokenize_with_spans(text)
    tags = spans_to_bio(text, spans)

    assert [token for token, _, _ in tokens] == ["Ali", "Khan", "works", "at", "Acme", "Corp", "in", "Dubai"]
    assert tags == ["B-NAME", "I-NAME", "O", "O", "B-COMPANY", "I-COMPANY", "O", "B-LOCATION"]

    for token, start, end in tokens:
        assert text[start:end] == token
    for index, tag in enumerate(tags):
        if tag.startswith("I-"):
            assert index > 0
            label = tag[2:]
            assert tags[index - 1] in ("B-" + label, "I-" + label)


# --- stratified split ----------------------------------------------------------


def make_records(n_common=90, n_rare=30):
    records = []
    for index in range(n_common):
        records.append({"id": f"common-{index}", "entities": [{"label": "NAME"}]})
    for index in range(n_rare):
        records.append(
            {
                "id": f"rare-{index}",
                "entities": [{"label": "NAME"}, {"label": "YEARS_EXPERIENCE"}],
            }
        )
    return records


def test_stratified_split_is_deterministic():
    records = make_records()
    assert stratified_split(records, seed=42) == stratified_split(records, seed=42)


def test_different_seed_changes_the_split():
    records = make_records()
    assert stratified_split(records, seed=1) != stratified_split(records, seed=2)


def test_split_covers_every_record_once():
    records = make_records()
    train, val, test = stratified_split(records, seed=42)

    assert sorted(train + val + test) == list(range(len(records)))
    assert set(train) & set(val) == set()
    assert set(train) & set(test) == set()
    assert set(val) & set(test) == set()


def test_split_is_about_80_10_10():
    records = make_records()
    train, val, test = stratified_split(records, seed=42)

    assert len(train) == 96
    assert len(val) == 12
    assert len(test) == 12


def test_rare_label_appears_in_every_split():
    records = make_records()
    train, val, test = stratified_split(records, seed=42)

    rare_indices = set()
    for index, record in enumerate(records):
        if record["id"].startswith("rare-"):
            rare_indices.add(index)

    assert rare_indices & set(train)
    assert rare_indices & set(val)
    assert rare_indices & set(test)


# --- saved split file ----------------------------------------------------------


def test_split_file_is_created_when_missing(tmp_path):
    records = make_records()
    split_file = tmp_path / "ner_split.json"

    train, val, test = load_or_make_ner_splits(records, split_file, seed=42)

    assert split_file.exists()
    info = json.loads(split_file.read_text(encoding="utf-8"))
    assert info["seed"] == 42
    assert sorted(info["train_indices"] + info["val_indices"] + info["test_indices"]) == list(range(len(records)))
    assert [record["id"] for record in train] == [records[index]["id"] for index in info["train_indices"]]
    assert [record["id"] for record in val] == [records[index]["id"] for index in info["val_indices"]]
    assert [record["id"] for record in test] == [records[index]["id"] for index in info["test_indices"]]


def test_split_file_saves_and_reuses_dataset_sha256(tmp_path):
    records = make_records()
    split_file = tmp_path / "ner_split.json"

    first_train, first_val, first_test = load_or_make_ner_splits(
        records, split_file, seed=42, dataset_sha256="abc123"
    )
    info = json.loads(split_file.read_text(encoding="utf-8"))
    assert info["dataset_sha256"] == "abc123"

    second_train, second_val, second_test = load_or_make_ner_splits(
        records, split_file, seed=42, dataset_sha256="abc123"
    )
    assert [record["id"] for record in first_train] == [record["id"] for record in second_train]
    assert [record["id"] for record in first_val] == [record["id"] for record in second_val]
    assert [record["id"] for record in first_test] == [record["id"] for record in second_test]


def test_split_file_rejects_a_different_dataset_sha256(tmp_path):
    records = make_records()
    split_file = tmp_path / "ner_split.json"
    load_or_make_ner_splits(records, split_file, seed=42, dataset_sha256="abc123")

    with pytest.raises(ValueError, match="does not match"):
        load_or_make_ner_splits(records, split_file, seed=42, dataset_sha256="different")


def test_saved_indices_are_reused(tmp_path):
    records = make_records(n_common=6, n_rare=0)
    split_file = tmp_path / "ner_split.json"
    info = {
        "dataset": "test",
        "seed": 42,
        "method": "test",
        "train_indices": [0, 1],
        "val_indices": [2],
        "test_indices": [3, 4, 5],
    }
    split_file.write_text(json.dumps(info), encoding="utf-8")

    train, val, test = load_or_make_ner_splits(records, split_file, seed=7)

    assert [record["id"] for record in train] == ["common-0", "common-1"]
    assert [record["id"] for record in val] == ["common-2"]
    assert [record["id"] for record in test] == ["common-3", "common-4", "common-5"]
