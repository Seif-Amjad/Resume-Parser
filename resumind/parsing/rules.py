"""Deterministic regex extractors: email, phone, links and years.

Owner: Ahmed. Every span returned here points exactly into the text that was
scanned, so it stays valid for ``ParsedResume.raw_text``.
"""

from __future__ import annotations

import re
from datetime import date

from resumind.parsing.cleaner import parse_heading
from resumind.schema import Entity

# The lookbehind starts each match at the first character, so long text stays fast.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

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
    r"(?<!\d)(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)['’]?\s+(?:of\s+)?"
    r"(?:professional\s+|relevant\s+|work\s+|industry\s+)?(?:experience|exp)\b",
    re.IGNORECASE,
)

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_PATTERN = (
    r"(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
)
# "Jan 2020", "Jan '20", "01/2020" or "2020-01".
_MONTH_DATE = (
    rf"(?:{_MONTH_PATTERN}\.?\s+(?:(?:19|20)\d{{2}}|['’]\d{{2}})"
    r"|(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}-(?:0[1-9]|1[0-2]))"
)
_MONTH_RANGE_RE = re.compile(
    rf"(?<![\w/])(?P<start>{_MONTH_DATE})\s*(?:-|–|—|to)\s*(?P<end>{_MONTH_DATE})(?![\w/])",
    re.IGNORECASE,
)
_MONTH_PRESENT_RE = re.compile(
    rf"(?<![\w/])(?P<start>{_MONTH_DATE})\s*(?:-|–|—|to)\s*(?:present|current|now)\b",
    re.IGNORECASE,
)
_EXPERIENCE_YEAR_RANGE_RE = re.compile(
    r"(?<!\d)(?P<start>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*(?P<end>(?:19|20)\d{2})(?!\d)",
    re.IGNORECASE,
)
_EXPERIENCE_PRESENT_RE = re.compile(
    r"(?<!\d)(?P<start>(?:19|20)\d{2})\s*(?:-|–|—|to)\s*(?:present|current|now)\b",
    re.IGNORECASE,
)


def _entity_sort_key(entity: Entity) -> int:
    return entity.start


def _span_overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for span_start, span_end in spans:
        if start < span_end and span_start < end:
            return True
    return False


def extract_emails(text: str) -> list[Entity]:
    """Email addresses in ``text``."""
    emails: list[Entity] = []
    for match in _EMAIL_RE.finditer(text):
        emails.append(
            Entity(
                text=match.group(),
                label="EMAIL",
                start=match.start(),
                end=match.end(),
                source="regex",
            )
        )
    return emails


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
    spans: list[tuple[int, int]] = []
    for start, end, _ in _link_matches(text):
        spans.append((start, end))
    return spans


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

        section = current_section
        heading = parse_heading(line)
        if heading:
            section, inline = heading
            if not inline:
                current_section = section

        if section != "education" and not _GRADUATION_CUE_RE.search(line):
            continue

        range_spans: list[tuple[int, int]] = []
        for match in _PRESENT_RANGE_RE.finditer(line):
            range_spans.append(match.span())
        for match in _MONTH_RANGE_RE.finditer(line):
            range_spans.append(match.span())
            year = _YEAR_RE.search(line, match.start("end"), match.end("end"))
            if year:
                years.append(int(year.group()))
                entities.append(
                    _year_entity(text, line_start + year.start(), line_start + year.end())
                )
        for match in _YEAR_RANGE_RE.finditer(line):
            range_spans.append(match.span())
            start = line_start + match.start("end")
            end = line_start + match.end("end")
            years.append(int(match.group("end")))
            entities.append(_year_entity(text, start, end))

        for match in _YEAR_RE.finditer(line):
            if _span_overlaps(match.start(), match.end(), range_spans):
                continue
            start = line_start + match.start()
            end = line_start + match.end()
            years.append(int(match.group()))
            entities.append(_year_entity(text, start, end))

    entities.sort(key=_entity_sort_key)
    return sorted(set(years)), entities


def _month_index(year: int, month: int) -> int:
    """Month index used for date arithmetic; January is month 1."""
    return year * 12 + month - 1


def _parse_month(value: str) -> int:
    """Month index of a date matched by ``_MONTH_DATE``."""
    if "/" in value:
        month, year = value.split("/")
    elif value[0].isdigit():
        year, month = value.split("-")
    else:
        name, year = value.split()
        month = _MONTHS[name.rstrip(".").lower()]
    year = year.lstrip("'’")
    if len(year) == 2:
        year = ("19" if year >= "70" else "20") + year
    return _month_index(int(year), int(month))


def _append_interval(intervals: list[tuple[int, int]], start: int, end: int) -> None:
    if end > start:
        intervals.append((start, end))


def _experience_intervals(
    text: str,
    current_year: int,
    current_month: int,
) -> list[tuple[int, int]]:
    """Month intervals from date ranges inside the experience section."""
    intervals: list[tuple[int, int]] = []
    current_section = "other"

    for line in text.splitlines():
        section = current_section
        heading = parse_heading(line)
        if heading:
            section, inline = heading
            if not inline:
                current_section = section

        if section != "experience":
            continue

        used_spans: list[tuple[int, int]] = []

        for match in _MONTH_RANGE_RE.finditer(line):
            start = _parse_month(match.group("start"))
            end = _parse_month(match.group("end"))
            _append_interval(intervals, start, end)
            used_spans.append(match.span())

        for match in _MONTH_PRESENT_RE.finditer(line):
            start = _parse_month(match.group("start"))
            end = _month_index(current_year, current_month)
            _append_interval(intervals, start, end)
            used_spans.append(match.span())

        for match in _EXPERIENCE_YEAR_RANGE_RE.finditer(line):
            if _span_overlaps(match.start(), match.end(), used_spans):
                continue
            start = int(match.group("start")) * 12
            end = int(match.group("end")) * 12
            _append_interval(intervals, start, end)
            used_spans.append(match.span())

        for match in _EXPERIENCE_PRESENT_RE.finditer(line):
            if _span_overlaps(match.start(), match.end(), used_spans):
                continue
            start = int(match.group("start")) * 12
            end = _month_index(current_year, current_month)
            _append_interval(intervals, start, end)
            used_spans.append(match.span())

    return intervals


def _interval_start(interval: tuple[int, int]) -> int:
    return interval[0]


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[list[int]]:
    """Merge overlapping month intervals so parallel jobs are counted once."""
    if not intervals:
        return []

    ordered = sorted(intervals, key=_interval_start)
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            if end > last[1]:
                last[1] = end
        else:
            merged.append([start, end])
    return merged


def extract_years_experience(
    text: str,
    current_year: int | None = None,
    current_month: int | None = None,
) -> tuple[float | None, list[Entity]]:
    """Total years of experience, from explicit phrases or experience dates."""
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

    if values:
        return max(values), entities

    if current_year is None:
        current_year = date.today().year
    if current_month is None:
        current_month = date.today().month

    intervals = _experience_intervals(text, current_year, current_month)
    merged = _merge_intervals(intervals)
    total_months = 0
    for start, end in merged:
        total_months += end - start

    if total_months <= 0:
        return None, []
    return round(total_months / 12, 1), []
