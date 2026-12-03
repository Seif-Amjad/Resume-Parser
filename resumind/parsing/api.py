"""Public parsing interface.

Owner: Ahmed. ``parse`` extracts text from a PDF, DOCX or TXT file and
``parse_text`` cleans it, splits sections, and runs the regex rules and the
skills dictionary. The NER layer fills name, location, companies,
designations, colleges and degrees in a later phase.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import BinaryIO

from resumind.parsing.cleaner import clean_text, split_sections
from resumind.parsing.extractor import extract_text, source_name
from resumind.parsing.rules import (
    extract_emails,
    extract_graduation_years,
    extract_links,
    extract_phones,
    extract_years_experience,
    link_spans,
)
from resumind.parsing.skills import extract_skills
from resumind.schema import ParsedResume


def _text_id(text: str) -> str:
    """Stable short id for a resume given as text (same text -> same id)."""
    return "resume-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _entity_sort_key(entity):
    return (entity.start, entity.end, entity.label)


def parse_text(text: str, resume_id: str | None = None) -> ParsedResume:
    """Parse a resume that is already plain text.

    ``raw_text`` is the cleaned text, so entity offsets index into it.
    """
    cleaned = clean_text(text)
    sections = split_sections(cleaned)

    emails = extract_emails(cleaned)
    phones = extract_phones(cleaned)
    links = extract_links(cleaned)
    graduation_years, year_entities = extract_graduation_years(cleaned)
    years_experience, experience_entities = extract_years_experience(cleaned)

    # Skills inside an email address or URL are not skills.
    excluded = []
    for entity in emails:
        excluded.append((entity.start, entity.end))
    for span in link_spans(cleaned):
        excluded.append(span)
    skills, skill_entities = extract_skills(cleaned, excluded_spans=excluded)

    entities = emails + phones + year_entities + experience_entities + skill_entities
    entities.sort(key=_entity_sort_key)

    return ParsedResume(
        resume_id=resume_id or _text_id(cleaned),
        raw_text=cleaned,
        sections=sections,
        email=emails[0].text if emails else None,
        phone=phones[0].text if phones else None,
        links=links,
        skills=skills,
        graduation_years=graduation_years,
        years_experience=years_experience,
        entities=entities,
        is_stub=True,
    )


def parse(file: str | os.PathLike | BinaryIO) -> ParsedResume:
    """Parse a PDF, DOCX or TXT resume given as a path or named binary file."""
    name = source_name(file)
    text = extract_text(file)

    parsed = parse_text(text, resume_id=Path(name).stem)
    parsed.source_file = name
    return parsed
