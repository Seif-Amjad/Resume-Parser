"""Tests for text extraction, cleaning and section splitting.

Owner: Ahmed.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document
from docx.shared import Inches

from resumind.parsing.api import parse, parse_text
from resumind.parsing.cleaner import SECTION_KEYS, clean_text, split_sections
from resumind.parsing.extractor import SUPPORTED_EXTENSIONS, extract_text, source_name

MATCHING = "Python developer. Built machine learning models and wrote SQL queries. contact: ali@mail.com"
FIXTURES = Path(__file__).parent / "fixtures"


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


def test_clean_text_joins_wrapped_words():
    assert clean_text("Experienced soft-\nware engineer") == "Experienced software engineer"
    assert clean_text("develop-\nment") == "development"
    assert clean_text("soft-   \nware") == "software"
    assert clean_text("2020-\n2021") == "2020-\n2021"


def test_clean_text_keeps_compound_hyphens():
    assert clean_text("full-\nstack developer") == "full-stack developer"
    assert clean_text("front-\nend engineer") == "front-end engineer"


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


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Skills: Python, SQL", {"skills": "Python, SQL"}),
        ("Skills - Python, SQL", {"skills": "Python, SQL"}),
        ("Skills — Python, SQL", {"skills": "Python, SQL"}),
        ("Summary - Backend engineer with 5 years.", {"summary": "Backend engineer with 5 years."}),
    ],
)
def test_split_sections_handles_inline_headings(line, expected):
    assert split_sections(line) == expected


def test_split_sections_appends_inline_heading_text():
    assert split_sections("SKILLS\nPython\nSkills: SQL")["skills"] == "Python\nSQL"


def test_split_sections_inline_heading_does_not_change_current_section():
    sections = split_sections(
        "EXPERIENCE\n"
        "Data Analyst at Acme\n"
        "Technologies: Python, SQL\n"
        "Built dashboards for sales"
    )

    assert sections["skills"] == "Python, SQL"
    assert sections["experience"] == "Data Analyst at Acme\nBuilt dashboards for sales"
    assert "Built dashboards for sales" not in sections["skills"]


@pytest.mark.parametrize(
    "heading",
    ["CERTIFICATIONS", "Honors & Awards", "Languages:", "Volunteering", "Courses"],
)
def test_split_sections_ends_a_section_at_other_headings(heading):
    sections = split_sections(f"EXPERIENCE\nIntern at Acme\n{heading}\nSome text")

    assert sections == {"experience": "Intern at Acme", "other": "Some text"}


def test_split_sections_keeps_programming_languages_in_skills():
    text = "SKILLS\nLanguages: Python, C++\nTools: Git"

    assert split_sections(text) == {"skills": "Python, C++\nGit"}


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


def test_parse_text_is_stub_until_rules_and_ner_are_wired():
    assert parse_text(MATCHING).is_stub is True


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
    document = Document()
    document.add_paragraph("Jane Doe")
    document.add_paragraph("EXPERIENCE")
    document.add_paragraph("Data Scientist at Acme")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Skills"
    table.cell(0, 1).text = "Python, SQL"

    path = tmp_path / "cv.docx"
    document.save(path)

    parsed = parse(path)
    assert parsed.resume_id == "cv"
    assert parsed.source_file == "cv.docx"
    assert parsed.sections["experience"] == "Data Scientist at Acme"
    assert parsed.sections["skills"] == "Python, SQL"


def test_extract_docx_includes_header_and_footer(tmp_path):
    document = Document()
    header = document.sections[0].header
    header.paragraphs[0].text = "Jane Doe"
    header.add_table(rows=1, cols=1, width=Inches(2)).cell(0, 0).text = "Header table"
    document.add_paragraph("Experience")
    footer = document.sections[0].footer
    footer.paragraphs[0].text = "Page 1"
    footer.add_table(rows=1, cols=1, width=Inches(2)).cell(0, 0).text = "Footer table"

    path = tmp_path / "cv.docx"
    document.save(path)

    lines = extract_text(path).splitlines()
    assert lines[:2] == ["Jane Doe", "Header table"]
    assert "Experience" in lines
    assert lines[-2:] == ["Page 1", "Footer table"]


def test_extract_docx_includes_first_page_header_and_footer(tmp_path):
    document = Document()
    section = document.sections[0]
    section.different_first_page_header_footer = True
    section.first_page_header.paragraphs[0].text = "Jane Doe"
    section.first_page_footer.paragraphs[0].text = "Page 1"
    document.add_paragraph("Experience")

    path = tmp_path / "cv.docx"
    document.save(path)

    lines = extract_text(path).splitlines()
    assert lines[0] == "Jane Doe"
    assert "Experience" in lines
    assert lines[-1] == "Page 1"


def test_extract_docx_preserves_body_order(tmp_path):
    document = Document()
    document.add_paragraph("Before")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Table"
    document.add_paragraph("After")

    path = tmp_path / "cv.docx"
    document.save(path)

    assert extract_text(path).splitlines() == ["Before", "Table", "After"]


def test_extract_docx_does_not_repeat_merged_cells(tmp_path):
    document = Document()
    horizontal = document.add_table(rows=1, cols=2)
    horizontal.cell(0, 0).merge(horizontal.cell(0, 1)).text = "Horizontal"
    document.add_paragraph("Between")
    vertical = document.add_table(rows=2, cols=1)
    vertical.cell(0, 0).merge(vertical.cell(1, 0)).text = "Vertical"

    path = tmp_path / "cv.docx"
    document.save(path)

    lines = extract_text(path).splitlines()
    assert lines.count("Horizontal") == 1
    assert lines.count("Vertical") == 1


def test_extract_docx_does_not_repeat_linked_header(tmp_path):
    document = Document()
    document.sections[0].header.paragraphs[0].text = "Jane Doe"
    document.add_paragraph("First section")
    document.add_section()
    document.add_paragraph("Second section")

    path = tmp_path / "cv.docx"
    document.save(path)

    assert extract_text(path).count("Jane Doe") == 1


def test_extract_docx_from_named_stream(tmp_path):
    document = Document()
    document.add_paragraph("Jane Doe")
    path = tmp_path / "cv.docx"
    document.save(path)

    stream = io.BytesIO(path.read_bytes())
    stream.name = "upload.docx"
    assert extract_text(stream) == "Jane Doe"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def test_extract_pdf_from_fixture():
    path = FIXTURES / "sample_resume.pdf"

    assert extract_text(path) == "Jane Doe\njane@mail.com\nSkills: Python, SQL"

    parsed = parse(path)
    assert parsed.sections["other"] == "Jane Doe\njane@mail.com"
    assert parsed.sections["skills"] == "Python, SQL"


def test_extract_pdf_joins_non_empty_pages_in_order():
    path = FIXTURES / "multipage_resume.pdf"
    assert extract_text(path) == "Page One Header\nPage Three Footer"


def test_extract_pdf_reads_two_columns_one_at_a_time():
    parsed = parse(FIXTURES / "two_column_resume.pdf")

    assert parsed.sections == {
        "other": "Jane Doe, Data Engineer in Cairo",
        "experience": "Intern at Acme\nJul 2024 - Jul 2025\nBuilt a parser",
        "skills": "Python\nSQL\nDocker",
    }
    assert parsed.years_experience == 1.0


def test_extract_pdf_keeps_right_aligned_dates_on_their_line():
    text = extract_text(FIXTURES / "right_aligned_dates.pdf")

    assert text == "EXPERIENCE\nIntern at Acme Jul 2024 - Jul 2025\nSKILLS\nPython, SQL"


def test_extract_pdf_warns_when_there_is_no_text():
    with pytest.warns(UserWarning, match="blank_page.pdf"):
        assert extract_text(FIXTURES / "blank_page.pdf") == ""


def test_extract_pdf_from_named_stream():
    stream = io.BytesIO((FIXTURES / "sample_resume.pdf").read_bytes())
    stream.name = "upload.pdf"
    assert extract_text(stream) == "Jane Doe\njane@mail.com\nSkills: Python, SQL"


def test_extract_pdf_rejects_corrupt_file(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="invalid or corrupt"):
        extract_text(path)
