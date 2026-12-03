"""Deterministic regex extractors: email, phone, links and years.

Owner: Ahmed. Every span returned here points exactly into the text that was
scanned, so it stays valid for ``ParsedResume.raw_text``.
"""

from __future__ import annotations

import re

from resumind.parsing.cleaner import parse_heading
from resumind.schema import Entity

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Phone-shaped runs; the digit count and date-style contents are checked after.
_PHONE_RE = re.compile(r"(?<![\w/+])(?:\+?\d|\(\d{1,4}\))[\d ().-]{6,16}\d(?![\w@/])")
_YEAR_CHAIN_RE = re.compile(r"\d{4}(?:[-.]\d{4})+")
_PHONE_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*(?:19|20)\d{2}\b")
_PHONE_DOTTED_DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}\b")

# http(s) URLs, www addresses and bare LinkedIn/GitHub profiles.
_LINK_RE = re.compile(
    r"(?<![\w@])(?:https?://|www\.)[^\s<>\"]+"
    r"|(?<![\w@])(?:linkedin|github)\.com/[^\s<>\"]+",
    re.IGNORECASE,
)

_PLAUSIBLE_YEAR = r"(?:19[7-9]\d|20[0-2]\d|203[0-2])"
_YEAR_RE = re.compile(rf"(?<!\d){_PLAUSIBLE_YEAR}(?!\d)")
_YEAR_RANGE_RE = re.compile(
    rf"(?<!\d)(?P<start>{_PLAUSIBLE_YEAR})\s*(?:-|–|—|to)\s*(?P<end>{_PLAUSIBLE_YEAR})(?!\d)",
    re.IGNORECASE,
)
_PRESENT_RANGE_RE = re.compile(
    rf"(?<!\d){_PLAUSIBLE_YEAR}\s*(?:-|–|—|to)\s*(?:present|current|now)\b",
    re.IGNORECASE,
)

_GRADUATION_CUE_RE = re.compile(
    r"\b(?:graduated|graduation|class of|expected graduation|b\.sc|bsc|m\.sc|msc|"
    r"bachelor|master['’]s|master of|ph\.d|phd|degree)\b",
    re.IGNORECASE,
)

_YEARS_EXPERIENCE_RE = re.compile(
    r"(?<!\d)(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?"
    r"(?:professional\s+|relevant\s+|work\s+|industry\s+)?(?:experience|exp)\b",
    re.IGNORECASE,
)


def extract_emails(text: str) -> list[Entity]:
    """Email addresses in ``text``."""
    return [
        Entity(text=m.group(), label="EMAIL", start=m.start(), end=m.end(), source="regex")
        for m in _EMAIL_RE.finditer(text)
    ]


def _is_phone(candidate: str) -> bool:
    """True for a 10-15 digit number that is not a date or year range."""
    if candidate.count("(") != candidate.count(")"):
        return False
    if _PHONE_YEAR_RANGE_RE.search(candidate) or _PHONE_DOTTED_DATE_RE.search(candidate):
        return False
    digits = re.sub(r"\D", "", candidate)
    return 10 <= len(digits) <= 15 and not _YEAR_CHAIN_RE.fullmatch(candidate)


def extract_phones(text: str) -> list[Entity]:
    """International and local phone numbers, ignoring dates and plain years."""
    phones: list[Entity] = []
    for match in _PHONE_RE.finditer(text):
        start, end = match.start(), match.end()
        while start < end and text[start] in " .-":
            start += 1
        while end > start and text[end - 1] in " .-":
            end -= 1
        number = text[start:end]
        if _is_phone(number):
            phones.append(Entity(text=number, label="PHONE", start=start, end=end, source="regex"))
    return phones


def _link_matches(text: str) -> list[tuple[int, int, str]]:
    """(start, end, url) for each URL, with trailing punctuation removed."""
    found: list[tuple[int, int, str]] = []
    for match in _LINK_RE.finditer(text):
        url = match.group().rstrip(".,;:!?)]}")
        if url:
            found.append((match.start(), match.start() + len(url), url))
    return found


def extract_links(text: str) -> list[str]:
    """URLs in order of appearance, deduplicated, without trailing punctuation."""
    links: list[str] = []
    for _, _, url in _link_matches(text):
        if url not in links:
            links.append(url)
    return links


def link_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the links returned by ``extract_links``."""
    return [(start, end) for start, end, _ in _link_matches(text)]


def _year_entity(text: str, start: int, end: int) -> Entity:
    """Entity for the graduation year at ``text[start:end]``."""
    return Entity(
        text=text[start:end],
        label="GRADUATION_YEAR",
        start=start,
        end=end,
        source="regex",
    )


def extract_graduation_years(text: str) -> tuple[list[int], list[Entity]]:
    """Plausible graduation years (1970-2032) from education and degree lines."""
    years: list[int] = []
    entities: list[Entity] = []
    current_section = "other"
    offset = 0

    for line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(line)

        heading = parse_heading(line)
        inline_education = False
        if heading:
            key, inline = heading
            if inline:
                inline_education = key == "education"
            else:
                current_section = key

        eligible = (
            current_section == "education"
            or inline_education
            or _GRADUATION_CUE_RE.search(line)
        )
        if not eligible:
            continue

        range_spans: list[tuple[int, int]] = []
        for match in _PRESENT_RANGE_RE.finditer(line):
            range_spans.append(match.span())
        for match in _YEAR_RANGE_RE.finditer(line):
            range_spans.append(match.span())
            start = line_start + match.start("end")
            end = line_start + match.end("end")
            years.append(int(match.group("end")))
            entities.append(_year_entity(text, start, end))

        for match in _YEAR_RE.finditer(line):
            if any(match.start() < end and start < match.end() for start, end in range_spans):
                continue
            start = line_start + match.start()
            end = line_start + match.end()
            years.append(int(match.group()))
            entities.append(_year_entity(text, start, end))

    entities.sort(key=lambda entity: entity.start)
    return sorted(set(years)), entities


def extract_years_experience(text: str) -> tuple[float | None, list[Entity]]:
    """Total "N years of experience" phrases, as the largest value found."""
    values: list[float] = []
    entities: list[Entity] = []
    for match in _YEARS_EXPERIENCE_RE.finditer(text):
        values.append(float(match.group(1)))
        entities.append(
            Entity(
                text=match.group(),
                label="YEARS_EXPERIENCE",
                start=match.start(),
                end=match.end(),
                source="regex",
            )
        )
    return (max(values) if values else None), entities
