"""Public parsing interface.

Owner: Ahmed. **This file is currently a STUB written by saif** so the rest
of the pipeline can run before the real parser exists. Ahmed replaces the
bodies of ``parse`` and ``parse_text`` with the real extraction + NER code;
the function names, arguments and return type must stay the same.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import BinaryIO

from resumind.schema import Entity, ParsedResume

# Simple email pattern, good enough for the stub. The real rule layer lives
# with Ahmed's regex module.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _text_id(text: str) -> str:
    """Stable short id for a resume given as text (same text -> same id)."""
    return "resume-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def parse_text(text: str, resume_id: str | None = None) -> ParsedResume:
    """Parse a resume that is already plain text.

    STUB: fills ``raw_text`` and finds the email address with a regex.
    All other fields stay empty until Ahmed's parser replaces this.
    """
    entities = [
        Entity(text=m.group(), label="EMAIL", start=m.start(), end=m.end(), source="regex")
        for m in _EMAIL_RE.finditer(text)
    ]
    return ParsedResume(
        resume_id=resume_id or _text_id(text),
        raw_text=text,
        email=entities[0].text if entities else None,
        entities=entities,
        is_stub=True,
    )


def parse(file: str | os.PathLike | BinaryIO) -> ParsedResume:
    """Parse a resume file (PDF, DOCX or TXT).

    ``file`` is either a path, or an open binary file object with a ``.name``
    attribute (for example Streamlit's ``UploadedFile``).

    STUB: only ``.txt`` files are supported. PDF and DOCX raise
    ``NotImplementedError`` until Ahmed's text extraction lands.
    """
    if isinstance(file, (str, os.PathLike)):
        path = Path(file)
        name = path.name
        suffix = path.suffix.lower()
        if suffix == ".txt":
            data = path.read_bytes()
    else:
        name = Path(getattr(file, "name", "resume.txt")).name
        suffix = Path(name).suffix.lower()
        if suffix == ".txt":
            data = file.read()

    if suffix != ".txt":
        raise NotImplementedError(
            f"Stub parser cannot read {suffix or 'this'} files ({name}); "
            "Ahmed's real parser will handle PDF and DOCX."
        )

    text = data.decode("utf-8", errors="replace")
    parsed = parse_text(text, resume_id=Path(name).stem)
    parsed.source_file = name
    return parsed
