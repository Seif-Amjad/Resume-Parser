"""Text cleaning and rule-based resume section splitting.

Owner: Ahmed.
"""

from __future__ import annotations

import re

#: Section keys allowed by the shared ``ParsedResume`` contract.
SECTION_KEYS: frozenset[str] = frozenset(
    {"summary", "education", "experience", "skills", "projects", "other"}
)

# Prefixes that normally form a compound word, so their hyphen is kept when a
# PDF or DOCX line wraps after it.
_COMPOUND_PREFIXES = frozenset(
    "full front back cross real open multi self end high low well cloud data "
    "object scikit non pre post sub micro co".split()
)

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]+)-\n(?=[A-Za-z])")
_EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]{2,}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HEADING_SEPARATORS = (":", "—", "–", "-")

#: Heading spellings that map to each section.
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
    "other": (
        "certifications",
        "certificates",
        "licenses and certifications",
        "certifications and courses",
        "courses and certifications",
        "courses",
        "training courses",
        "coursework",
        "relevant coursework",
        "languages",
        "awards",
        "honors",
        "honors and awards",
        "awards and honors",
        "volunteering",
        "volunteer experience",
        "volunteer work",
        "extracurricular activities",
        "publications",
        "memberships",
        "interests",
        "hobbies",
        "hobbies and interests",
        "references",
        "contact",
        "contact information",
        "personal information",
    ),
}


def _normalise_heading(line: str) -> str:
    """Lowercase a heading and reduce it to plain words."""
    text = line.casefold().replace("&", " and ").replace("/", " and ")
    text = _NON_ALNUM_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


_HEADING_KEYS: dict[str, str] = {
    _normalise_heading(alias): key
    for key, aliases in _RAW_HEADINGS.items()
    for alias in aliases
}


def _join_hyphenated(match: re.Match[str]) -> str:
    word = match.group(1)
    return f"{word}-" if word.lower() in _COMPOUND_PREFIXES else word


def clean_text(text: str) -> str:
    """Normalise line endings, whitespace and hyphenated line breaks.

    Already-clean text is returned unchanged, so entity offsets stay valid.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", " ").replace("\u00a0", " ")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _HYPHEN_BREAK_RE.sub(_join_hyphenated, text)
    text = _EXTRA_BLANK_LINES_RE.sub("\n\n", text)
    text = _HORIZONTAL_SPACE_RE.sub(" ", text)
    return text.strip()


def parse_heading(line: str) -> tuple[str, str] | None:
    """Return ``(section_key, inline_content)`` for a heading line, else None."""
    line = line.strip().lstrip("#").strip()
    if not line:
        return None

    for separator in _HEADING_SEPARATORS:
        prefix, found, rest = line.partition(separator)
        if found:
            key = _HEADING_KEYS.get(_normalise_heading(prefix))
            if key:
                return key, rest.strip()

    # Known limitation: headings glued to their content without a separator,
    # such as "SkillsAnalytical reasoning...", are not detected.
    key = _HEADING_KEYS.get(_normalise_heading(line))
    return (key, "") if key else None


def split_sections(text: str) -> dict[str, str]:
    """Split resume text into sections using line-level heading heuristics."""
    grouped: dict[str, list[str]] = {}
    current = "other"

    for line in text.splitlines():
        heading = parse_heading(line)
        if heading:
            key, inline = heading
            if inline and key == "other" and current == "skills":
                # "Languages: Python, SQL" is part of the skills list.
                grouped[current].append(inline)
            elif inline:
                # Inline headings only contribute text; they do not start a section.
                grouped.setdefault(key, []).append(inline)
            else:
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
