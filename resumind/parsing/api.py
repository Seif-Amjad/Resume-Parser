"""Public parsing interface.

Owner: Ahmed. ``parse`` extracts text from a PDF, DOCX or TXT file and
``parse_text`` cleans it, splits sections and finds emails. The remaining
fields are filled by the rule, skills and NER layers in later phases.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import BinaryIO

from resumind.parsing.cleaner import clean_text, split_sections
from resumind.parsing.extractor import extract_text, source_name
from resumind.schema import Entity, ParsedResume

# Simple email pattern, good enough for the stub. The real rule layer lives
# with Ahmed's regex module.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _text_id(text: str) -> str:
    """Stable short id for a resume given as text (same text -> same id)."""
    return "resume-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def parse_text(text: str, resume_id: str | None = None) -> ParsedResume:
    """Parse a resume that is already plain text.

    ``raw_text`` is the cleaned text, so entity offsets index into it.
    """
    cleaned = clean_text(text)
    sections = split_sections(cleaned)

    entities = [
        Entity(text=m.group(), label="EMAIL", start=m.start(), end=m.end(), source="regex")
        for m in _EMAIL_RE.finditer(cleaned)
    ]

    return ParsedResume(
        resume_id=resume_id or _text_id(cleaned),
        raw_text=cleaned,
        sections=sections,
        email=entities[0].text if entities else None,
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
