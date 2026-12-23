"""Text extraction from PDF, DOCX and TXT resumes.

Owner: Ahmed. PDF and DOCX support use optional libraries that are imported
only when those file types are read.
"""

from __future__ import annotations

import io
import os
import warnings
from pathlib import Path
from typing import Any, BinaryIO

from resumind.parsing.cleaner import parse_heading

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})

# Narrowest empty strip, in PDF points, that counts as a gap between columns.
_COLUMN_GAP = 10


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
    """Extract PDF text page by page, skipping empty pages. Warns if there is none."""
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError(
            "PDF support requires pdfplumber; run `pip install pdfplumber`."
        ) from exc

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [_page_text(page).strip() for page in pdf.pages]
    except Exception as exc:
        raise ValueError(f"Could not read PDF file {name!r}: invalid or corrupt.") from exc

    text = "\n".join(page for page in pages if page)
    if not text:
        warnings.warn(f"No text found in PDF file {name!r}: it may be a scanned image.")
    return text


def _page_text(page: Any) -> str:
    """Page text, with the left column before the right one in a two-column block."""
    block = _find_columns(page)
    if block is None:
        return page.extract_text() or ""

    top, bottom, middle = block
    parts = [
        _page_text(page.filter(lambda obj: _center(obj)[1] < top)),
        page.filter(
            lambda obj: top <= _center(obj)[1] <= bottom and _center(obj)[0] < middle
        ).extract_text(),
        page.filter(
            lambda obj: top <= _center(obj)[1] <= bottom and _center(obj)[0] >= middle
        ).extract_text(),
        _page_text(page.filter(lambda obj: _center(obj)[1] > bottom)),
    ]
    return "\n".join(part for part in parts if part)


def _center(obj: dict[str, Any]) -> tuple[float, float]:
    return (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2


def _find_columns(page: Any) -> tuple[float, float, float] | None:
    """(top, bottom, middle x) of the tallest two-column block, or None.

    Both sides need a section heading of their own, so right-aligned dates in
    a one-column resume are not taken for a column.
    """
    from pdfplumber.utils import cluster_objects

    rows = cluster_objects(page.extract_words(), "top", tolerance=3)
    middles = set()
    for row in rows:
        row.sort(key=lambda word: word["x0"])
        for index, word in enumerate(row):
            if _is_heading(row[index:]):
                middles.add(word["x0"] - _COLUMN_GAP / 2)

    best = None
    best_rows = 0
    for middle in sorted(middles):
        block: list[list[dict[str, Any]]] = []
        for row in rows + [None]:
            if row is not None and not _crosses(row, middle):
                block.append(row)
                continue
            if len(block) > best_rows and _has_two_headings(block, middle):
                best_rows = len(block)
                best = (
                    min(word["top"] for word in block[0]),
                    max(word["bottom"] for word in block[-1]),
                    middle,
                )
            block = []
    return best


def _crosses(row: list[dict[str, Any]], middle: float) -> bool:
    """True when a word of the row is inside the gap around ``middle``."""
    for word in row:
        if word["x0"] < middle + _COLUMN_GAP / 2 and word["x1"] > middle - _COLUMN_GAP / 2:
            return True
    return False


def _has_two_headings(rows: list[list[dict[str, Any]]], middle: float) -> bool:
    """True when there is a section heading on each side of ``middle``."""
    left = right = False
    for row in rows:
        left = left or _is_heading([word for word in row if word["x1"] <= middle])
        right = right or _is_heading([word for word in row if word["x0"] >= middle])
    return left and right


def _is_heading(words: list[dict[str, Any]]) -> bool:
    heading = parse_heading(" ".join(word["text"] for word in words))
    return heading is not None and not heading[1]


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
