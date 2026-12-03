"""Skills extraction with a spaCy PhraseMatcher and a regex pass.

Owner: Ahmed. The dictionary lives in ``skills_vocab.json``; aliases are
lowercased to canonical names and short ambiguous terms only match in their
exact case.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from resumind.schema import Entity

_VOCAB = json.loads(Path(__file__).with_name("skills_vocab.json").read_text(encoding="utf-8"))

# spaCy splits these into punctuation tokens, so they are matched by regex.
_REGEX_SKILLS = frozenset(
    {
        "c++",
        "c#",
        ".net",
        "asp.net",
        "node.js",
        "f#",
        "ci/cd",
        "vue.js",
        "next.js",
        "scikit-learn",
        "full-stack",
    }
)
_REGEX_RE = re.compile(
    r"(?<![A-Za-z0-9+#.])("
    + "|".join(re.escape(term) for term in sorted(_REGEX_SKILLS, key=len, reverse=True))
    + r")(?![A-Za-z0-9+#])(?!\.[A-Za-z0-9])",
    re.IGNORECASE,
)

_CANONICAL = {term: term for term in _VOCAB["skills"]}
_CANONICAL.update(_VOCAB["aliases"])
_CASE_SENSITIVE = {term.lower() for term in _VOCAB["case_sensitive"]}

# Normal terms match in any case; short/ambiguous ones only in exact form.
_LOWER_TERMS = {
    term: canonical
    for term, canonical in _CANONICAL.items()
    if term not in _REGEX_SKILLS and term not in _CASE_SENSITIVE
}
_ORTH_TERMS = {term: _CANONICAL[term.lower()] for term in _VOCAB["case_sensitive"]}


@lru_cache(maxsize=1)
def _matchers() -> tuple[Any, Any, Any]:
    """Build the blank English pipeline and both phrase matchers once."""
    import spacy
    from spacy.matcher import PhraseMatcher

    nlp = spacy.blank("en")
    lower = PhraseMatcher(nlp.vocab, attr="LOWER")
    orth = PhraseMatcher(nlp.vocab, attr="ORTH")
    lower.add("SKILL", [nlp.make_doc(term) for term in _LOWER_TERMS])
    orth.add("SKILL", [nlp.make_doc(term) for term in _ORTH_TERMS])
    return nlp, lower, orth


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and span_start < end for span_start, span_end in spans)


def extract_skills(
    text: str,
    excluded_spans: list[tuple[int, int]] | None = None,
) -> tuple[list[str], list[Entity]]:
    """Canonical skills in ``text`` plus their exact character spans.

    Matches overlapping ``excluded_spans`` (emails, URLs) are ignored.
    """
    excluded = excluded_spans or []
    nlp, lower, orth = _matchers()
    doc = nlp.make_doc(text)

    spans: list[tuple[int, int]] = []
    for matcher in (lower, orth):
        for _, start, end in matcher(doc):
            spans.append((doc[start].idx, doc[end - 1].idx + len(doc[end - 1])))
    spans.extend(match.span() for match in _REGEX_RE.finditer(text))

    skills: set[str] = set()
    entities: list[Entity] = []
    kept: list[tuple[int, int]] = []

    # Longest span first, so "machine learning" beats "learning" and
    # "javascript" never leaves a stray "java".
    for start, end in sorted(set(spans), key=lambda span: (-(span[1] - span[0]), span[0])):
        if _overlaps(start, end, excluded) or _overlaps(start, end, kept):
            continue
        canonical = _CANONICAL.get(" ".join(text[start:end].lower().split()))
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

    entities.sort(key=lambda entity: entity.start)
    return sorted(skills), entities
