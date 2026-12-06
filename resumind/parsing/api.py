"""Public parsing interface.

Owner: Ahmed. ``parse`` extracts text from a PDF, DOCX or TXT file and
``parse_text`` cleans it, splits sections, and runs the regex rules and the
skills dictionary. With ``use_ner=True`` the DistilBERT NER model adds the
open-ended fields (name, companies, designations, colleges, degrees,
locations), and its entities are fused with the deterministic ones.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from resumind.parsing.cleaner import clean_text, split_sections
from resumind.parsing.extractor import extract_text, source_name
from resumind.parsing.ner import DEFAULT_MODEL_DIR, load_ner_model, predict_entities
from resumind.parsing.rules import (
    extract_emails,
    extract_graduation_years,
    extract_links,
    extract_phones,
    extract_years_experience,
    link_spans,
)
from resumind.parsing.skills import extract_skills
from resumind.schema import Entity, ParsedResume

#: Open-ended entities: the NER model is the authority for these.
NER_FIELDS = ("NAME", "COMPANY", "DESIGNATION", "COLLEGE", "DEGREE", "LOCATION")

#: Deterministic entities: the regex rules and the skills dictionary are the authority.
RULE_FIELDS = ("EMAIL", "PHONE", "GRADUATION_YEAR", "YEARS_EXPERIENCE", "SKILL")

# Loaded NER models, by path, so each one is loaded only once.
_NER_MODELS = {}


@dataclass
class RuleOutput:
    """Everything ``rules.py`` and ``skills.py`` find in one text."""

    emails: list[Entity]
    phones: list[Entity]
    links: list[str]
    graduation_years: list[int]
    years_experience: float | None
    skills: list[str]
    entities: list[Entity]


def _text_id(text: str) -> str:
    """Stable short id for a resume given as text (same text -> same id)."""
    return "resume-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _entity_sort_key(entity):
    return (entity.start, entity.end, entity.label)


def _first_text(entities, label):
    """The text of the first entity with ``label``, or None."""
    for entity in entities:
        if entity.label == label:
            return entity.text
    return None


def _entity_texts(entities, label):
    """Distinct texts of the entities with ``label``, keeping their case."""
    texts = []
    for entity in entities:
        if entity.label != label:
            continue
        text = entity.text.strip()
        if text and text not in texts:
            texts.append(text)
    return texts


def _spans_overlap(start, end, spans):
    for span_start, span_end in spans:
        if start < span_end and span_start < end:
            return True
    return False


def merge_entities(rule_entities, ner_entities):
    """Deterministic entities plus the NER entities they do not already cover.

    Structural rule spans (EMAIL, PHONE, GRADUATION_YEAR, YEARS_EXPERIENCE)
    win over overlapping NER predictions, so a contact detail or date is never
    mis-tagged as a name, company or location. SKILL spans stay alongside any
    overlapping NER entity, because a skill often sits inside a role or company
    name (for example "Java" in "Java Developer"). NER predictions outside
    ``NER_FIELDS`` are dropped, and identical (label, start, end) spans are
    kept once. The result is sorted by (start, end, label).
    """
    merged = []
    structural_spans = []
    seen = set()
    for entity in rule_entities:
        key = (entity.label, entity.start, entity.end)
        if key in seen:
            continue
        seen.add(key)
        merged.append(entity)
        if entity.label != "SKILL":
            structural_spans.append((entity.start, entity.end))

    for entity in ner_entities:
        if entity.label not in NER_FIELDS:
            continue
        key = (entity.label, entity.start, entity.end)
        if key in seen:
            continue
        if _spans_overlap(entity.start, entity.end, structural_spans):
            continue
        seen.add(key)
        merged.append(entity)

    merged.sort(key=_entity_sort_key)
    return merged


def extract_rules(text: str) -> RuleOutput:
    """Run the regex rules and the skills dictionary on ``text``."""
    emails = extract_emails(text)
    phones = extract_phones(text)
    links = extract_links(text)
    graduation_years, year_entities = extract_graduation_years(text)
    years_experience, experience_entities = extract_years_experience(text)

    # Skills inside an email address or URL are not skills.
    excluded = []
    for entity in emails:
        excluded.append((entity.start, entity.end))
    for span in link_spans(text):
        excluded.append(span)
    skills, skill_entities = extract_skills(text, excluded_spans=excluded)

    entities = emails + phones + year_entities + experience_entities + skill_entities
    entities.sort(key=_entity_sort_key)

    return RuleOutput(
        emails=emails,
        phones=phones,
        links=links,
        graduation_years=graduation_years,
        years_experience=years_experience,
        skills=skills,
        entities=entities,
    )


def _get_ner_model(model_path):
    """Load the NER model the first time it is needed, then reuse it."""
    key = str(model_path)
    if key not in _NER_MODELS:
        _NER_MODELS[key] = load_ner_model(key)
    return _NER_MODELS[key]


def _ner_entities(text, model_dir, ner_predictor):
    """NER entities for one text, from an injected predictor/model or from ``model_dir``."""
    if callable(ner_predictor):
        return ner_predictor(text)

    if ner_predictor is not None:
        tokenizer, model = ner_predictor
        return predict_entities(text, model, tokenizer)

    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No NER model at {model_path}. Train one first with "
            "`python scripts/train_ner.py`, or pass a loaded model or callable "
            "through ner_predictor=..."
        )

    tokenizer, model = _get_ner_model(model_path)
    return predict_entities(text, model, tokenizer)


def parse_text(
    text: str,
    resume_id: str | None = None,
    use_ner: bool = False,
    model_dir: str | os.PathLike = DEFAULT_MODEL_DIR,
    ner_predictor=None,
) -> ParsedResume:
    """Parse a resume that is already plain text.

    ``raw_text`` is the cleaned text, so entity offsets index into it. The
    default is deterministic (rules and skills only). With ``use_ner=True``
    the NER model is loaded from ``model_dir`` and cached for later calls,
    unless ``ner_predictor`` gives a callable ``text -> list[Entity]`` or an
    already loaded ``(tokenizer, model)`` pair, which is reused across
    documents. ``is_stub`` is True for the deterministic default and False
    once NER runs.
    """
    cleaned = clean_text(text)
    sections = split_sections(cleaned)
    rules = extract_rules(cleaned)

    ner_entities = []
    if use_ner:
        ner_entities = _ner_entities(cleaned, model_dir, ner_predictor)

    entities = merge_entities(rules.entities, ner_entities)

    return ParsedResume(
        resume_id=resume_id or _text_id(cleaned),
        raw_text=cleaned,
        sections=sections,
        name=_first_text(entities, "NAME"),
        email=_first_text(entities, "EMAIL"),
        phone=_first_text(entities, "PHONE"),
        links=rules.links,
        location=_first_text(entities, "LOCATION"),
        skills=rules.skills,
        degrees=_entity_texts(entities, "DEGREE"),
        colleges=_entity_texts(entities, "COLLEGE"),
        graduation_years=rules.graduation_years,
        companies=_entity_texts(entities, "COMPANY"),
        designations=_entity_texts(entities, "DESIGNATION"),
        years_experience=rules.years_experience,
        entities=entities,
        is_stub=not use_ner,
    )


def parse(
    file: str | os.PathLike | BinaryIO,
    use_ner: bool = False,
    model_dir: str | os.PathLike = DEFAULT_MODEL_DIR,
    ner_predictor=None,
) -> ParsedResume:
    """Parse a PDF, DOCX or TXT resume given as a path or named binary file."""
    name = source_name(file)
    text = extract_text(file)

    parsed = parse_text(
        text,
        resume_id=Path(name).stem,
        use_ner=use_ner,
        model_dir=model_dir,
        ner_predictor=ner_predictor,
    )
    parsed.source_file = name
    return parsed
