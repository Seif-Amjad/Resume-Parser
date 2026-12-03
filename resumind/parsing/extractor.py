"""Plain-text extraction from PDF, DOCX and TXT resumes.

Owner: Ahmed.

``extract_text(file)`` accepts either a filesystem path or an open binary
stream with a ``.name`` attribute (for example ``io.BytesIO`` or Streamlit's
``UploadedFile``) and returns the document's text.

The optional third-party readers are imported lazily inside the extraction
functions so that importing ``resumind.parsing`` never requires them. This is
what keeps the minimal CI environment (pytest only) working.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import BinaryIO

#: File types this module knows how to read.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})


def source_name(file: str | os.PathLike[str] | BinaryIO) -> str:
    """Return the original file name (with extension) for ``file``.

    Paths use their final component. File objects use their ``.name``
    attribute, which Streamlit's ``UploadedFile`` provides; browsers sometimes
    send a full client-side path there, so only the final component is kept.
    """
    if isinstance(file, (str, os.PathLike)):
        return Path(file).name

    name = getattr(file, "name", None)
    if isinstance(name, (str, os.PathLike)):
        # Browsers can send a Windows client-side path ("C:\fakepath\cv.pdf")
        # even when the server runs on POSIX, so split on both separators.
        name = os.fspath(name).replace("\\", "/").rsplit("/", 1)[-1]
        if name:
            return name

    raise ValueError(
        "Cannot determine the file name of this binary stream; pass a file "
        "path or set a .name attribute such as 'resume.pdf'."
    )


def file_suffix(file: str | os.PathLike[str] | BinaryIO) -> str:
    """Lowercase extension of ``file``, including the leading dot."""
    return Path(source_name(file)).suffix.lower()


def extract_text(file: str | os.PathLike[str] | BinaryIO) -> str:
    """Extract the text of a ``.pdf``, ``.docx`` or ``.txt`` resume.

    Args:
        file: A path, or an open binary file object with a ``.name``.

    Returns:
        The document text. PDF pages are joined with a single newline.
        A valid document that contains no extractable text yields ``""``.

    Raises:
        ValueError: If the extension is unsupported, or the PDF/DOCX file is
            invalid or corrupt.
        ImportError: If reading that file type needs an optional package that
            is not installed (``pdfplumber`` or ``python-docx``).
    """
    name = source_name(file)
    suffix = Path(name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type {suffix or '<none>'!r} for {name!r}; "
            f"supported extensions are {supported}."
        )

    data = _read_bytes(file)
    if suffix == ".txt":
        return _extract_txt(data)
    if suffix == ".pdf":
        return _extract_pdf(data, name)
    return _extract_docx(data, name)


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def _read_bytes(file: str | os.PathLike[str] | BinaryIO) -> bytes:
    """Read the whole file as bytes, whether it is a path or a stream."""
    if isinstance(file, (str, os.PathLike)):
        return Path(file).read_bytes()

    read = getattr(file, "read", None)
    if not callable(read):
        raise TypeError(
            "file must be a path or a binary file object with a .read() "
            f"method, got {type(file).__name__}"
        )

    # Parsing always starts at the beginning; this also lets a reopened
    # UploadedFile be parsed again after a previous read.
    seek = getattr(file, "seek", None)
    if callable(seek):
        try:
            seek(0)
        except (OSError, ValueError):
            pass

    data = read()
    if isinstance(data, str):
        return data.encode("utf-8")
    try:
        return bytes(data)
    except TypeError as exc:
        raise TypeError(
            f"file.read() must return bytes, got {type(data).__name__}"
        ) from exc


def _extract_txt(data: bytes) -> str:
    """Decode a text file as UTF-8, replacing undecodable bytes."""
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes, name: str) -> str:
    """Extract text page by page from a PDF using pdfplumber."""
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading PDF files requires the optional dependency 'pdfplumber'. "
            "Install it with `pip install pdfplumber`."
        ) from exc

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
    except Exception as exc:
        raise ValueError(
            f"Could not read PDF file {name!r}: the file is invalid or corrupt."
        ) from exc

    return "\n".join(page for page in pages if page)


def _extract_docx(data: bytes, name: str) -> str:
    """Extract paragraphs and table cell text from a DOCX file."""
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading DOCX files requires the optional dependency "
            "'python-docx' (import name 'docx'). Install it with "
            "`pip install python-docx`."
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(
            f"Could not read DOCX file {name!r}: the file is invalid or corrupt."
        ) from exc

    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)

    return "\n".join(part.strip() for part in parts if part.strip())
