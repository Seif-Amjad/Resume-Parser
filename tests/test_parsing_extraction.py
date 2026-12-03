"""Tests for Phase 1 parsing: extraction, cleaning and section splitting.

Owner: Ahmed. Optional readers are skipped when their package is not
installed, so this module still collects in the minimal CI environment.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path

import pytest

from resumind.parsing import extractor
from resumind.parsing.api import parse, parse_text
from resumind.parsing.cleaner import SECTION_KEYS, clean_text, split_sections
from resumind.parsing.extractor import SUPPORTED_EXTENSIONS, extract_text, source_name

MATCHING = "Python developer. Built machine learning models and wrote SQL queries. contact: ali@mail.com"


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------


def test_clean_text_is_non_destructive_on_already_clean_text():
    clean = "Jane Doe\njane@mail.com\n\nEXPERIENCE\nData Scientist at Acme (2020-2024)"
    assert clean_text(MATCHING) == MATCHING
    assert clean_text(clean) == clean


def test_clean_text_normalises_line_endings_and_horizontal_spaces():
    raw = "  Jane  Doe\r\n\r\n\r\nData\t\tScientist  \r\n"
    assert clean_text(raw) == "Jane Doe\n\nData Scientist"


def test_clean_text_replaces_null_and_non_breaking_spaces():
    assert clean_text("Jane\x00Doe\u00a0\nCairo") == "Jane Doe\nCairo"


def test_clean_text_joins_hyphenated_line_breaks():
    assert clean_text("Experienced soft-\nware engineer") == "Experienced software engineer"
    assert clean_text("soft-   \nware") == "software"
    # Date ranges must not be glued together.
    assert clean_text("2020-\n2021") == "2020-\n2021"


def test_clean_text_strips_trailing_whitespace_and_extra_blank_lines():
    assert clean_text("a  \nb\t\n\n\n\nc") == "a\nb\n\nc"


def test_clean_text_is_idempotent():
    raw = "  Jane  Doe\r\n\r\n\r\nsoft-\nware  \n\n\n"
    once = clean_text(raw)
    assert clean_text(once) == once


# ---------------------------------------------------------------------------
# split_sections
# ---------------------------------------------------------------------------


def test_split_sections_groups_common_headings():
    text = (
        "Jane Doe\n"
        "jane@example.com\n"
        "\n"
        "SUMMARY\n"
        "Data scientist with five years of experience.\n"
        "\n"
        "EXPERIENCE\n"
        "Acme - Data Scientist (2020-2024)\n"
        "\n"
        "Education:\n"
        "B.Sc. Computer Science\n"
        "\n"
        "Technical Skills\n"
        "Python, SQL\n"
        "\n"
        "Projects\n"
        "Resume parser\n"
    )

    sections = split_sections(text)

    assert sections == {
        "other": "Jane Doe\njane@example.com",
        "summary": "Data scientist with five years of experience.",
        "experience": "Acme - Data Scientist (2020-2024)",
        "education": "B.Sc. Computer Science",
        "skills": "Python, SQL",
        "projects": "Resume parser",
    }
    assert set(sections) <= SECTION_KEYS


@pytest.mark.parametrize(
    "heading",
    ["SUMMARY", "Summary", "summary:", "## Summary", "Professional Summary"],
)
def test_split_sections_heading_matching_is_case_insensitive(heading):
    assert split_sections(f"{heading}\nA short profile.") == {"summary": "A short profile."}


def test_split_sections_puts_preamble_in_other():
    sections = split_sections("Jane Doe\nCairo, Egypt\n\nSKILLS\nPython")
    assert sections["other"] == "Jane Doe\nCairo, Egypt"
    assert sections["skills"] == "Python"


def test_split_sections_omits_empty_sections():
    sections = split_sections("SUMMARY\n\nSKILLS\nPython")
    assert sections == {"skills": "Python"}


def test_split_sections_without_headings_returns_other():
    text = "Jane Doe\nI have experience in Python and SQL."
    assert split_sections(text) == {"other": text}


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_split_sections_empty_text_returns_no_sections(text):
    assert split_sections(text) == {}


def test_split_sections_does_not_treat_words_inside_sentences_as_headings():
    text = "I have experience in Python and my skills include SQL."
    assert split_sections(text) == {"other": text}


def test_split_sections_returns_only_allowed_keys():
    assert set(split_sections("SUMMARY\nA\nEDUCATION\nB\nEXPERIENCE\nC")) <= SECTION_KEYS


# ---------------------------------------------------------------------------
# extractor
# ---------------------------------------------------------------------------


def test_extractor_does_not_import_optional_readers_eagerly():
    tree = ast.parse(Path(extractor.__file__).read_text(encoding="utf-8"))
    eager_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            eager_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            eager_imports.add(node.module.split(".")[0])
    assert "pdfplumber" not in eager_imports
    assert "docx" not in eager_imports


def test_source_name_accepts_paths_and_named_streams(tmp_path):
    assert source_name(tmp_path / "nested" / "cv.pdf") == "cv.pdf"

    stream = io.BytesIO(b"text")
    stream.name = "C:\\fakepath\\cv.docx"  # browsers can send a client-side path
    assert source_name(stream) == "cv.docx"

    with pytest.raises(ValueError, match="file name"):
        source_name(io.BytesIO(b"text"))


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------


def test_extract_txt_from_path(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_bytes("Jane Doe\r\nPython developer".encode("utf-8"))
    assert extract_text(path) == "Jane Doe\r\nPython developer"


def test_extract_txt_from_named_stream():
    stream = io.BytesIO(b"Caf\xe9")  # not valid UTF-8
    stream.name = "cv.txt"
    assert extract_text(stream) == "Caf\ufffd"


def test_parse_txt_cleans_text_and_splits_sections(tmp_path):
    path = tmp_path / "ali_cv.txt"
    path.write_bytes("Ali Hassan\r\n\r\n\r\nSKILLS\r\nPython,  SQL".encode("utf-8"))

    parsed = parse(path)

    assert parsed.raw_text == "Ali Hassan\n\nSKILLS\nPython, SQL"
    assert parsed.sections == {"other": "Ali Hassan", "skills": "Python, SQL"}
    assert parsed.resume_id == "ali_cv"
    assert parsed.source_file == "ali_cv.txt"


def test_parse_uploaded_txt_object():
    upload = io.BytesIO(b"Jane Doe\n\nEXPERIENCE\nData Scientist")
    upload.name = "jane_cv.txt"

    parsed = parse(upload)

    assert parsed.resume_id == "jane_cv"
    assert parsed.source_file == "jane_cv.txt"
    assert parsed.sections["experience"] == "Data Scientist"


# ---------------------------------------------------------------------------
# Unsupported types
# ---------------------------------------------------------------------------


def test_extract_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "cv.csv"
    path.write_text("name,email", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(path)


def test_parse_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "cv.md"
    path.write_text("# Jane Doe", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse(path)


def test_extract_rejects_stream_without_a_name():
    with pytest.raises(ValueError, match="file name"):
        extract_text(io.BytesIO(b"Jane Doe"))


def test_supported_extensions_are_the_documented_ones():
    assert SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".txt"}


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------


def test_extract_docx_reads_paragraphs_and_table_cells(tmp_path):
    docx = pytest.importorskip("docx")

    document = docx.Document()
    document.add_paragraph("Jane Doe")
    document.add_paragraph("EXPERIENCE")
    document.add_paragraph("Data Scientist at Acme")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Skills"
    table.cell(0, 1).text = "Python, SQL"

    path = tmp_path / "cv.docx"
    document.save(path)

    text = extract_text(path)
    assert "Jane Doe" in text
    assert "Data Scientist at Acme" in text
    assert "Python, SQL" in text

    parsed = parse(path)
    assert parsed.resume_id == "cv"
    assert parsed.source_file == "cv.docx"
    assert parsed.sections["experience"] == "Data Scientist at Acme"
    assert parsed.sections["skills"] == "Python, SQL"


def test_extract_docx_from_named_stream(tmp_path):
    docx = pytest.importorskip("docx")

    document = docx.Document()
    document.add_paragraph("Jane Doe")
    path = tmp_path / "cv.docx"
    document.save(path)

    stream = io.BytesIO(path.read_bytes())
    stream.name = "upload.docx"
    assert extract_text(stream) == "Jane Doe"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf(pages: list[str]) -> bytes:
    """Build a tiny valid PDF with one line of text per page, with no deps."""
    page_ids = [3 + 2 * index for index in range(len(pages))]
    font_id = 3 + 2 * len(pages)
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"),
    ]
    for page_id, page_text in zip(page_ids, pages):
        content_id = page_id + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(page_text)}) Tj ET".encode("latin-1")
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + obj + b"\nendobj\n"

    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def test_extract_pdf_joins_non_empty_pages(tmp_path):
    pytest.importorskip("pdfplumber")

    path = tmp_path / "cv.pdf"
    path.write_bytes(_build_pdf(["Jane Doe", "SKILLS", "Python, SQL"]))

    assert extract_text(path) == "Jane Doe\nSKILLS\nPython, SQL"

    parsed = parse(path)
    assert parsed.resume_id == "cv"
    assert parsed.source_file == "cv.pdf"
    assert parsed.sections["other"] == "Jane Doe"
    assert parsed.sections["skills"] == "Python, SQL"


def test_extract_pdf_skips_pages_without_text(tmp_path):
    pytest.importorskip("pdfplumber")

    path = tmp_path / "cv.pdf"
    path.write_bytes(_build_pdf(["Jane Doe", "", "EXPERIENCE", "Data Scientist"]))

    assert extract_text(path) == "Jane Doe\nEXPERIENCE\nData Scientist"


def test_extract_pdf_from_named_stream(tmp_path):
    pytest.importorskip("pdfplumber")

    stream = io.BytesIO(_build_pdf(["Jane Doe"]))
    stream.name = "upload.pdf"
    assert extract_text(stream) == "Jane Doe"


def test_extract_pdf_rejects_corrupt_file(tmp_path):
    pytest.importorskip("pdfplumber")

    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="invalid or corrupt"):
        extract_text(path)
