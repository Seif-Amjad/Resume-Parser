"""Text extraction from PDF, DOCX and TXT resumes.

Owner: Ahmed. PDF and DOCX support use optional libraries that are imported
only when those file types are read.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, BinaryIO

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})


def source_name(file: str | os.PathLike[str] | BinaryIO) -> str:
    """Return the original file name (with extension) for ``file``."""
    if isinstance(file, (str, os.PathLike)):
        return Path(file).name

    name = getattr(file, "name", None)
    if not name:
        raise ValueError("Cannot determine the file name: file object has no .name attribute.")
    return str(name).replace("\\", "/").rsplit("/", 1)[-1]


def extract_text(file: str | os.PathLike[str] | BinaryIO) -> str:
    """Extract text from a ``.pdf``, ``.docx`` or ``.txt`` resume."""
    name = source_name(file)
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type {suffix or '<none>'!r} for {name!r}.")

    data = _read_bytes(file)
    if suffix == ".txt":
        return data.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        return _extract_pdf(data, name)
    return _extract_docx(data, name)


def _read_bytes(file: str | os.PathLike[str] | BinaryIO) -> bytes:
    """Read a path or seekable binary stream from the beginning."""
    if isinstance(file, (str, os.PathLike)):
        return Path(file).read_bytes()
    file.seek(0)
    return file.read()


def _extract_pdf(data: bytes, name: str) -> str:
    """Extract PDF text page by page, skipping empty pages."""
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError(
            "PDF support requires pdfplumber; run `pip install pdfplumber`."
        ) from exc

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
    except Exception as exc:
        raise ValueError(f"Could not read PDF file {name!r}: invalid or corrupt.") from exc

    return "\n".join(page for page in pages if page)


def _extract_docx(data: bytes, name: str) -> str:
    """Extract DOCX headers, body and footers in document order."""
    try:
        import docx
    except ImportError as exc:
        raise ImportError(
            "DOCX support requires python-docx; run `pip install python-docx`."
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Could not read DOCX file {name!r}: invalid or corrupt.") from exc

    sections = document.sections
    odd_even = document.settings.odd_and_even_pages_header_footer
    parts: list[str] = []

    for index, section in enumerate(sections):
        headers = [section.header]
        if section.different_first_page_header_footer:
            headers.insert(0, section.first_page_header)
        if odd_even:
            headers.append(section.even_page_header)
        for header in headers:
            if index == 0 or not header.is_linked_to_previous:
                parts.extend(_docx_parts(header))

    parts.extend(_docx_parts(document))

    for index, section in enumerate(sections):
        footers = [section.footer]
        if section.different_first_page_header_footer:
            footers.insert(0, section.first_page_footer)
        if odd_even:
            footers.append(section.even_page_footer)
        for footer in footers:
            if index == 0 or not footer.is_linked_to_previous:
                parts.extend(_docx_parts(footer))

    return "\n".join(parts)


def _docx_parts(container: Any) -> list[str]:
    """Paragraph and table text from a DOCX body, header, footer or cell."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    parts: list[str] = []
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                parts.append(text)
        elif isinstance(block, Table):
            seen_cells: set = set()
            for row in block.rows:
                for cell in row.cells:
                    # Vertical merged cells compare unequal in python-docx 1.2, so use the XML cell.
                    if cell._tc in seen_cells:
                        continue
                    seen_cells.add(cell._tc)
                    text = cell.text.strip()
                    if text:
                        parts.append(text)
    return parts
