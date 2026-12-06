"""Tests for the hybrid parser: rule/NER entity fusion and parse_text wiring.

Fast tests need no torch and no model files. The optional slow test loads the
trained model from models/ner/ when it exists locally.
"""

from pathlib import Path

import pytest

import resumind.parsing.api as parsing_api
from resumind.parsing.api import NER_FIELDS, RULE_FIELDS, merge_entities, parse_text
from resumind.schema import Entity

RESUME = (
    "Jane Doe\n"
    "jane.doe@mail.com\n"
    "+20 10 1234 5678\n"
    "Education\n"
    "B.Sc in Computer Science, Cairo University, 2022\n"
    "Experience\n"
    "5 years of experience\n"
    "Skills\n"
    "Python, Django, Docker\n"
    "Worked at Google as Senior Engineer in Cairo.\n"
)


def make_entity(text, label, start, end, source):
    return Entity(text=text, label=label, start=start, end=end, source=source)


def find_entity(text, needle, label, from_end=False):
    """An NER entity for the first (or last) occurrence of needle in text."""
    if from_end:
        start = text.rindex(needle)
    else:
        start = text.index(needle)
    return make_entity(needle, label, start, start + len(needle), "ner")


def stub_predictor(text):
    """A fake NER model: one entity per NER field."""
    return [
        find_entity(text, "Jane Doe", "NAME"),
        find_entity(text, "Google", "COMPANY"),
        find_entity(text, "Senior Engineer", "DESIGNATION"),
        find_entity(text, "Cairo University", "COLLEGE"),
        find_entity(text, "B.Sc in Computer Science", "DEGREE"),
        find_entity(text, "Cairo", "LOCATION", from_end=True),
    ]


@pytest.fixture(autouse=True)
def clear_ner_model_cache(monkeypatch):
    """Every test starts with an empty module-level NER model cache."""
    monkeypatch.setattr(parsing_api, "_NER_MODELS", {})


# ---------------------------------------------------------------------------
# Entity fusion
# ---------------------------------------------------------------------------


def test_merge_entities_keeps_ner_fields_and_prefers_rule_spans():
    rule_entities = [
        make_entity("a@b.com", "EMAIL", 0, 7, "regex"),
        make_entity("Python", "SKILL", 8, 14, "dictionary"),
    ]
    ner_entities = [
        # Wrong-label predictions never reach the merged list.
        make_entity("a@b.com", "EMAIL", 0, 7, "ner"),
        make_entity("Python", "SKILL", 8, 14, "ner"),
        make_entity("2019", "GRADUATION_YEAR", 30, 34, "ner"),
        make_entity("5 years", "YEARS_EXPERIENCE", 40, 47, "ner"),
        # Overlaps the rule EMAIL span, so the rule wins.
        make_entity("Alice", "NAME", 0, 5, "ner"),
        make_entity("Google", "COMPANY", 20, 26, "ner"),
        make_entity("Paris", "LOCATION", 50, 55, "ner"),
        # Exact duplicate is kept once.
        make_entity("Bob", "NAME", 60, 63, "ner"),
        make_entity("Bob", "NAME", 60, 63, "ner"),
    ]

    merged = merge_entities(rule_entities, ner_entities)

    assert [(entity.label, entity.start, entity.end) for entity in merged] == [
        ("EMAIL", 0, 7),
        ("SKILL", 8, 14),
        ("COMPANY", 20, 26),
        ("LOCATION", 50, 55),
        ("NAME", 60, 63),
    ]
    assert merged[0].source == "regex"
    assert merged[1].source == "dictionary"
    assert merged[2].source == "ner"
    for entity in merged:
        assert entity.label in NER_FIELDS or entity.label in RULE_FIELDS


def test_merge_entities_keeps_skills_alongside_overlapping_ner_spans():
    rule_entities = [
        make_entity("Java", "SKILL", 0, 4, "dictionary"),
    ]
    ner_entities = [
        make_entity("Java Developer", "DESIGNATION", 0, 14, "ner"),
        make_entity("Oracle", "COMPANY", 18, 24, "ner"),
    ]

    merged = merge_entities(rule_entities, ner_entities)

    assert [(entity.text, entity.label) for entity in merged] == [
        ("Java", "SKILL"),
        ("Java Developer", "DESIGNATION"),
        ("Oracle", "COMPANY"),
    ]


# ---------------------------------------------------------------------------
# parse_text wiring
# ---------------------------------------------------------------------------

CAREER_LINE = "Java Developer at Oracle\njane.doe@mail.com\n"


def career_predictor(text):
    """A fake NER model for a role that contains a skill and an email."""
    return [
        find_entity(text, "Java Developer", "DESIGNATION"),
        find_entity(text, "Oracle", "COMPANY"),
        find_entity(text, "jane", "NAME"),
    ]


def test_parse_text_keeps_skill_and_ner_fields_on_the_same_span():
    parsed = parse_text(CAREER_LINE, use_ner=True, ner_predictor=career_predictor)

    assert parsed.skills == ["java", "oracle"]
    assert parsed.designations == ["Java Developer"]
    assert parsed.companies == ["Oracle"]

    found = set()
    for entity in parsed.entities:
        found.add((entity.text, entity.label))
    assert ("Java", "SKILL") in found
    assert ("Java Developer", "DESIGNATION") in found
    assert ("Oracle", "COMPANY") in found

    # EMAIL is structural, so the overlapping NER NAME is still dropped.
    assert parsed.email == "jane.doe@mail.com"
    assert parsed.name is None


def test_parse_text_with_ner_predictor_fills_both_field_groups():
    parsed = parse_text(RESUME, use_ner=True, ner_predictor=stub_predictor)

    assert parsed.email == "jane.doe@mail.com"
    assert parsed.phone == "+20 10 1234 5678"
    assert parsed.skills == ["django", "docker", "python"]
    assert parsed.graduation_years == [2022]
    assert parsed.years_experience == 5.0
    assert parsed.is_stub is False

    assert parsed.name == "Jane Doe"
    assert parsed.companies == ["Google"]
    assert parsed.designations == ["Senior Engineer"]
    assert parsed.colleges == ["Cairo University"]
    assert parsed.degrees == ["B.Sc in Computer Science"]
    assert parsed.location == "Cairo"

    for entity in parsed.entities:
        assert parsed.raw_text[entity.start:entity.end] == entity.text
    assert [entity.start for entity in parsed.entities] == sorted(
        entity.start for entity in parsed.entities
    )


def test_parse_text_without_ner_stays_deterministic():
    plain = parse_text(RESUME)
    missing_model = parse_text(RESUME, model_dir=Path("models/does-not-exist"))

    assert plain.to_dict() == missing_model.to_dict()
    assert plain.email == "jane.doe@mail.com"
    assert plain.name is None
    assert plain.companies == []
    assert plain.location is None
    assert plain.is_stub is True
    for entity in plain.entities:
        assert entity.label in RULE_FIELDS
        assert entity.source in {"regex", "dictionary"}


def test_parse_text_with_ner_requires_a_trained_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_ner.py"):
        parse_text(RESUME, use_ner=True, model_dir=tmp_path / "missing")


def test_parse_text_unpacks_tokenizer_then_model_from_model_dir(tmp_path, monkeypatch):
    tokenizer = object()
    model = object()
    calls = []

    def fake_load_ner_model(name_or_path):
        calls.append(("load", name_or_path))
        return tokenizer, model

    def fake_predict_entities(text, received_model, received_tokenizer):
        calls.append(("predict", text, received_model, received_tokenizer))
        return []

    monkeypatch.setattr(parsing_api, "load_ner_model", fake_load_ner_model)
    monkeypatch.setattr(parsing_api, "predict_entities", fake_predict_entities)

    parsed = parse_text(RESUME, use_ner=True, model_dir=tmp_path)

    assert calls[0] == ("load", str(tmp_path))
    assert calls[1][0] == "predict"
    assert calls[1][1] == parsed.raw_text
    assert calls[1][2] is model
    assert calls[1][3] is tokenizer
    assert parsed.is_stub is False


def test_parse_text_loads_the_model_once_for_repeated_calls(tmp_path, monkeypatch):
    tokenizer = object()
    model = object()
    loaded = []

    def fake_load_ner_model(name_or_path):
        loaded.append(name_or_path)
        return tokenizer, model

    def fake_predict_entities(text, received_model, received_tokenizer):
        return []

    monkeypatch.setattr(parsing_api, "load_ner_model", fake_load_ner_model)
    monkeypatch.setattr(parsing_api, "predict_entities", fake_predict_entities)

    first = parse_text(RESUME, use_ner=True, model_dir=tmp_path)
    second = parse_text(RESUME, use_ner=True, model_dir=tmp_path)

    assert loaded == [str(tmp_path)]
    assert first.to_dict() == second.to_dict()


def test_parse_text_accepts_tokenizer_model_pair_ordered_like_load_ner_model(monkeypatch):
    tokenizer = object()
    model = object()
    calls = []

    def fake_predict_entities(text, received_model, received_tokenizer):
        calls.append((text, received_model, received_tokenizer))
        return []

    monkeypatch.setattr(parsing_api, "predict_entities", fake_predict_entities)

    parsed = parse_text(RESUME, use_ner=True, ner_predictor=(tokenizer, model))

    assert calls[0][0] == parsed.raw_text
    assert calls[0][1] is model
    assert calls[0][2] is tokenizer
    assert parsed.is_stub is False


# ---------------------------------------------------------------------------
# Slow: the real model
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_model_predicts_name_and_contact_fields():
    model_dir = Path("models/ner")
    if not model_dir.exists():
        pytest.skip("models/ner is not trained (run scripts/train_ner.py)")

    parsed = parse_text(RESUME, use_ner=True, model_dir=model_dir)

    assert parsed.email == "jane.doe@mail.com"
    assert parsed.name is not None
    assert "python" in parsed.skills
    assert parsed.is_stub is False
