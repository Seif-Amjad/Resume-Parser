"""Non-destructive text cleaning and rule-based resume section splitting.

Owner: Ahmed.

``clean_text`` normalises line endings and whitespace without changing text
that is already clean, so entity offsets computed later stay valid.

``split_sections`` looks for section headings on their own line (for example
``EXPERIENCE`` or ``Technical Skills:``) and groups the lines beneath them.
It only ever returns the section keys agreed in ``docs/INTERFACES.md``.
"""

from __future__ import annotations

import re

#: Section keys allowed by the shared ``ParsedResume`` contract.
SECTION_KEYS: frozenset[str] = frozenset(
    {"summary", "education", "experience", "skills", "projects", "other"}
)

# Only join letters: "2020-\n2021" is a date range, not a split word.
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[A-Za-z])")
_EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]{2,}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

#: Heading spellings that map to each section. They are normalised with
#: ``_normalise_heading`` below, so capitalisation, punctuation and ``&`` do
#: not matter.
_RAW_HEADINGS: dict[str, tuple[str, ...]] = {
    "summary": (
        "summary",
        "professional summary",
        "career summary",
        "executive summary",
        "profile",
        "professional profile",
        "personal profile",
        "about",
        "about me",
        "objective",
        "career objective",
        "professional objective",
        "personal statement",
        "overview",
        "career overview",
    ),
    "education": (
        "education",
        "education history",
        "educational background",
        "education and training",
        "education and qualifications",
        "academic background",
        "academic qualifications",
        "academic history",
        "academic credentials",
        "qualifications",
    ),
    "experience": (
        "experience",
        "work experience",
        "professional experience",
        "employment experience",
        "employment history",
        "work history",
        "career history",
        "job history",
        "professional background",
        "relevant experience",
        "industry experience",
        "internship",
        "internships",
        "internship experience",
    ),
    "skills": (
        "skills",
        "skill set",
        "technical skills",
        "key skills",
        "core skills",
        "soft skills",
        "competencies",
        "core competencies",
        "key competencies",
        "technical competencies",
        "expertise",
        "areas of expertise",
        "skills and expertise",
        "technical expertise",
        "proficiencies",
        "technical proficiencies",
        "technologies",
        "tools",
        "tools and technologies",
        "technologies and tools",
        "programming languages",
    ),
    "projects": (
        "projects",
        "personal projects",
        "academic projects",
        "selected projects",
        "key projects",
        "side projects",
        "project experience",
        "projects and achievements",
        "portfolio",
    ),
}


def _normalise_heading(line: str) -> str:
    """Lowercase a heading and reduce it to plain words for matching."""
    text = line.casefold()
    text = text.replace("&", " and ").replace("/", " and ")
    text = _NON_ALNUM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


_HEADINGS: dict[str, frozenset[str]] = {
    key: frozenset(_normalise_heading(alias) for alias in aliases)
    for key, aliases in _RAW_HEADINGS.items()
}


def clean_text(text: str) -> str:
    """Normalise line endings, whitespace and PDF line-break artefacts.

    The function is idempotent and leaves text that is already clean
    unchanged, which is what lets ``parse_text`` use the cleaned string as
    ``raw_text`` while entity offsets keep pointing at the same characters.

    Transformations, in order:

    * ``\\r\\n`` and ``\\r`` become ``\\n``;
    * NUL (``\\x00``) and non-breaking spaces (``\\u00a0``) become spaces;
    * whitespace at the end of each line is removed;
    * a hyphen at the end of a line is joined to the next word
      (``"soft-\\nware"`` becomes ``"software"``);
    * three or more newlines collapse to one blank line;
    * two or more horizontal spaces collapse to one;
    * leading and trailing whitespace is stripped.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", " ").replace("\u00a0", " ")

    # Strip line ends before joining hyphenated words so "word-   \nnext"
    # also becomes "wordnext".
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _HYPHEN_BREAK_RE.sub("", text)
    text = _EXTRA_BLANK_LINES_RE.sub("\n\n", text)
    text = _HORIZONTAL_SPACE_RE.sub(" ", text)
    return text.strip()


def _heading_key(line: str) -> str | None:
    """Return the section key if ``line`` is a recognised heading."""
    stripped = line.strip()
    if not stripped:
        return None

    # Accept Markdown-style headings ("## Experience").
    stripped = stripped.lstrip("#").strip()
    normalised = _normalise_heading(stripped)

    for key, aliases in _HEADINGS.items():
        if normalised in aliases:
            return key
    return None


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into sections using line-level heading heuristics.

    Headings are matched case-insensitively against common English names
    (``SUMMARY``, ``Work Experience``, ``Technical Skills:`` ...). Only
    whole lines count, so the word "experience" inside a sentence does not
    start a new section.

    Text before the first recognised heading is returned under ``"other"``.
    Sections whose body is empty are omitted, and the returned keys are
    always a subset of :data:`SECTION_KEYS`.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    grouped: dict[str, list[str]] = {}
    current = "other"

    for line in text.splitlines():
        key = _heading_key(line)
        if key is not None:
            current = key
            grouped.setdefault(current, [])
            continue
        grouped.setdefault(current, []).append(line)

    sections: dict[str, str] = {}
    for key, lines in grouped.items():
        body = "\n".join(lines).strip()
        if body:
            sections[key] = body
    return sections
