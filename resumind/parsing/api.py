"""Public parsing interface.

Owner: Ahmed.

``parse(file)`` extracts text from a PDF, DOCX or TXT file and hands it to
``parse_text``. ``parse_text`` cleans the text, splits it into sections and
finds contact details; the NER and rule layers are wired in during the next
phases. The function names, arguments and return type are frozen by
``docs/INTERFACES.md``.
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

    The text is normalised with :func:`clean_text` and divided into sections
    with :func:`split_sections`. Email addresses are found with a regex for
    now; the remaining fields are filled by the rule and NER layers in later
    phases.

    ``raw_text`` is the cleaned text, so every entity offset indexes into it.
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
        is_stub=False,
    )


def parse(file: str | os.PathLike | BinaryIO) -> ParsedResume:
    """Parse a resume file (PDF, DOCX or TXT).

    ``file`` is either a path, or an open binary file object with a ``.name``
    attribute (for example Streamlit's ``UploadedFile``).

    The returned ``resume_id`` is the file name without its extension and
    ``source_file`` keeps the original file name.
    """
    name = source_name(file)
    text = extract_text(file)

    parsed = parse_text(text, resume_id=Path(name).stem)
    parsed.source_file = name
    return parsed
