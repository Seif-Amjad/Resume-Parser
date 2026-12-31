"""Skills extraction with a spaCy PhraseMatcher and a regex pass.

Owner: Ahmed. The dictionary lives in ``skills_vocab.json``; aliases are
lowercased to canonical names and short ambiguous terms only match in their
exact case.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from resumind.schema import Entity

_VOCAB = json.loads(Path(__file__).with_name("skills_vocab.json").read_text(encoding="utf-8"))

# Canonical skill -> itself, plus every alias -> its canonical skill.
_CANONICAL = {}
for term in _VOCAB["skills"]:
    _CANONICAL[term] = term
for term, canonical in _VOCAB["aliases"].items():
    _CANONICAL[term] = canonical

_CASE_SENSITIVE = set()
for term in _VOCAB["case_sensitive"]:
    _CASE_SENSITIVE.add(term.lower())

# Everyday words that only count inside a list, unless written in their exact form.
_AMBIGUOUS = set(_VOCAB["ambiguous"])

# Phrases that contain a skill name but are not a skill, like "American Express".
_NOT_SKILLS = set(_VOCAB["not_skills"])

# spaCy splits terms with punctuation into several tokens, so match those with regex.
_REGEX_SKILLS = set()
for term in _CANONICAL:
    if term in _CASE_SENSITIVE:
        continue
    for char in "+#./&":
        if char in term:
            _REGEX_SKILLS.add(term)
            break

_REGEX_TERMS = sorted(_REGEX_SKILLS, key=len, reverse=True)
_REGEX_PATTERN = ""
for term in _REGEX_TERMS:
    if _REGEX_PATTERN:
        _REGEX_PATTERN += "|"
    _REGEX_PATTERN += re.escape(term)
_REGEX_RE = re.compile(
    r"(?<![A-Za-z0-9+#.])(" + _REGEX_PATTERN + r")(?![A-Za-z0-9+#])(?!\.[A-Za-z0-9])",
    re.IGNORECASE,
)

# Normal terms match in any case; short or ambiguous ones only in exact form.
_LOWER_TERMS = {}
for term, canonical in _CANONICAL.items():
    if term in _REGEX_SKILLS or (term in _CASE_SENSITIVE and term not in _AMBIGUOUS):
        continue
    _LOWER_TERMS[term] = canonical

_ORTH_TERMS = {}
for term in _VOCAB["case_sensitive"]:
    _ORTH_TERMS[term] = _CANONICAL[term.lower()]

_MATCHERS = None


def _matchers():
    """Build the blank English pipeline and both phrase matchers once."""
    global _MATCHERS
    if _MATCHERS is None:
        import spacy
        from spacy.matcher import PhraseMatcher

        nlp = spacy.blank("en")
        lower = PhraseMatcher(nlp.vocab, attr="LOWER")
        orth = PhraseMatcher(nlp.vocab, attr="ORTH")

        lower_patterns = []
        for term in [*_LOWER_TERMS, *_NOT_SKILLS]:
            lower_patterns.append(nlp.make_doc(term))
        lower.add("SKILL", lower_patterns)

        orth_patterns = []
        for term in _ORTH_TERMS:
            orth_patterns.append(nlp.make_doc(term))
        orth.add("SKILL", orth_patterns)

        _MATCHERS = (nlp, lower, orth)
    return _MATCHERS


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for span_start, span_end in spans:
        if start < span_end and span_start < end:
            return True
    return False


def _match_span(doc, start: int, end: int) -> tuple[int, int]:
    span_start = doc[start].idx
    span_end = doc[end - 1].idx + len(doc[end - 1])
    return span_start, span_end


def _blocked_by_symbol(text: str, start: int, end: int) -> bool:
    """True for short skills inside compounds like C-level or R&D."""
    if start > 0 and text[start - 1] in "-&":
        return True
    if end < len(text) and text[end] in "-&":
        return True
    return False


def _in_list(text: str, start: int, end: int) -> bool:
    """True when the word is an item of its own, as in "Java, Spring, SQL"."""
    before = text[max(0, start - 5) : start].rstrip(" ").lower()
    after = text[end : end + 5].lstrip(" ").lower()
    starts = not before or before[-1] in ",;:|/•·-(\n" or before.endswith(" and")
    ends = not after or after[0] in ",;|/.)\n" or after.startswith("and ")
    return starts and ends


def _is_excel_before_new_line(phrase: str) -> bool:
    """True for "Excel" ending a line before "In ..." or "At ...": the skill, not "excel in"."""
    return re.fullmatch(r"(?i:excel)\s*\n\s*(?:In|At)", phrase) is not None


def _span_sort_key(span: tuple[int, int]) -> tuple[int, int]:
    return (-(span[1] - span[0]), span[0])


def _entity_sort_key(entity: Entity) -> int:
    return entity.start


def extract_skills(
    text: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[list[str], list[Entity]]:
    """Canonical skills in ``text`` plus their exact character spans.

    Matches overlapping ``excluded_spans`` (emails, URLs) are ignored.
    """
    excluded = excluded_spans or []
    nlp, lower, orth = _matchers()
    # spaCy counts a line break as a token; a space keeps "machine\nlearning" together.
    flat = text.replace("\n", " ")
    doc = nlp.make_doc(flat)

    spans: list[tuple[int, int]] = []
    for _, start, end in lower(doc):
        span_start, span_end = _match_span(doc, start, end)
        if text[span_start:span_end].lower() in _AMBIGUOUS:
            if not _in_list(text, span_start, span_end):
                continue
        spans.append((span_start, span_end))

    for _, start, end in orth(doc):
        span_start, span_end = _match_span(doc, start, end)
        if _blocked_by_symbol(text, span_start, span_end):
            continue
        spans.append((span_start, span_end))

    for match in _REGEX_RE.finditer(flat):
        spans.append(match.span())

    skills: set[str] = set()
    entities: list[Entity] = []
    kept: list[tuple[int, int]] = []

    # Longest span first, so "machine learning" beats "learning" and
    # "javascript" never leaves a stray "java".
    for start, end in sorted(set(spans), key=_span_sort_key):
        if _overlaps(start, end, excluded) or _overlaps(start, end, kept):
            continue
        term = " ".join(text[start:end].lower().split())
        if _is_excel_before_new_line(text[start:end]):
            continue
        if term in _NOT_SKILLS:
            kept.append((start, end))
            continue
        canonical = _CANONICAL.get(term)
        if not canonical:
            continue
        kept.append((start, end))
        skills.add(canonical)
        entities.append(
            Entity(
                text=text[start:end],
                label="SKILL",
                start=start,
                end=end,
                source="dictionary",
            )
        )

    entities.sort(key=_entity_sort_key)
    return sorted(skills), entities
