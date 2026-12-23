"""Shared data schema: the records passed between the three workstreams.

Every module in ResuMind talks to the others only through these types:

    parse(file)            -> ParsedResume         (Ahmed,       resumind.parsing)
    classify(text)         -> CategoryPrediction   (Abdelrahman, resumind.classification)
    screen(jd, resumes)    -> ScreeningResult      (saif,        resumind.pipeline)

Each record is a dataclass with ``to_dict()`` / ``from_dict()`` so it can be
turned into plain JSON-friendly dicts (for the Streamlit app, CSV export and
saved evaluation outputs) and rebuilt again without losing information.

See docs/INTERFACES.md for a plain-English version of this contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Label sets
# ---------------------------------------------------------------------------

#: Entity labels produced by parsing (NER, regex rules, skills dictionary).
#: They follow the labels of the DataTurks "Resume Entities for NER" dataset.
ENTITY_LABELS: frozenset[str] = frozenset(
    {
        "NAME",
        "EMAIL",
        "PHONE",
        "LOCATION",
        "DESIGNATION",
        "COMPANY",
        "COLLEGE",
        "DEGREE",
        "GRADUATION_YEAR",
        "SKILL",
        "YEARS_EXPERIENCE",
    }
)

#: Where an entity came from.
ENTITY_SOURCES: frozenset[str] = frozenset({"ner", "regex", "dictionary"})

#: Fit labels of the resume-job-description-fit dataset, worst to best.
FIT_LABELS: tuple[str, ...] = ("No Fit", "Potential Fit", "Good Fit")


# ---------------------------------------------------------------------------
# Parsing output (Ahmed)
# ---------------------------------------------------------------------------


@dataclass
class Entity:
    """One labelled span of resume text.

    ``start`` and ``end`` are character offsets into ``ParsedResume.raw_text``
    (Python slice convention: ``raw_text[start:end] == text``). Offsets let the
    bias-masking step replace exactly the right characters, and let us compare
    predictions with gold annotations independent of any tokenizer.
    """

    text: str
    label: str
    start: int
    end: int
    source: str = "ner"
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.label not in ENTITY_LABELS:
            raise ValueError(f"Unknown entity label {self.label!r}; expected one of {sorted(ENTITY_LABELS)}")
        if self.source not in ENTITY_SOURCES:
            raise ValueError(f"Unknown entity source {self.source!r}; expected one of {sorted(ENTITY_SOURCES)}")
        if not 0 <= self.start <= self.end:
            raise ValueError(f"Invalid span: start={self.start}, end={self.end}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Entity:
        return cls(**data)


@dataclass
class ParsedResume:
    """Structured fields extracted from one resume.

    Only ``resume_id`` and ``raw_text`` are required; every other field may be
    empty when the parser could not find it. ``skills`` are lowercase,
    normalised names (e.g. "python", "machine learning") so they can be
    compared as sets against the skills found in a job description.
    """

    resume_id: str
    raw_text: str
    source_file: str | None = None
    sections: dict[str, str] = field(default_factory=dict)

    # Contact and personal details (these are what bias masking hides)
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    links: list[str] = field(default_factory=list)
    location: str | None = None

    # Qualifications
    skills: list[str] = field(default_factory=list)
    degrees: list[str] = field(default_factory=list)
    colleges: list[str] = field(default_factory=list)
    graduation_years: list[int] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)
    designations: list[str] = field(default_factory=list)
    years_experience: float | None = None

    # Every labelled span found in raw_text
    entities: list[Entity] = field(default_factory=list)

    # True while the output comes from a stub, not the real parser
    is_stub: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedResume:
        data = dict(data)
        data["entities"] = [Entity.from_dict(e) for e in data.get("entities", [])]
        return cls(**data)


# ---------------------------------------------------------------------------
# Classification output (Abdelrahman)
# ---------------------------------------------------------------------------


@dataclass
class CategoryPrediction:
    """Predicted job category of a resume (e.g. "Information-Technology")."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    is_stub: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CategoryPrediction:
        return cls(**data)


# ---------------------------------------------------------------------------
# Screening output (saif)
# ---------------------------------------------------------------------------


@dataclass
class CandidateResult:
    """One resume scored against a job description.

    ``score`` is the final combined score in [0, 1] used for ranking.
    ``component_scores`` holds the separate signals it was built from
    ("semantic", "fit", "skills", "experience"; unknown ones are left out), so
    the app and the report can explain *why* a candidate ranked where they did.
    """

    resume_id: str
    rank: int
    score: float
    fit_label: str
    fit_probabilities: dict[str, float] = field(default_factory=dict)
    component_scores: dict[str, float] = field(default_factory=dict)
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    category: CategoryPrediction | None = None
    parsed: ParsedResume | None = None

    def __post_init__(self) -> None:
        if self.fit_label not in FIT_LABELS:
            raise ValueError(f"Unknown fit label {self.fit_label!r}; expected one of {FIT_LABELS}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if self.rank < 1:
            raise ValueError(f"rank starts at 1, got {self.rank}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateResult:
        data = dict(data)
        if data.get("category") is not None:
            data["category"] = CategoryPrediction.from_dict(data["category"])
        if data.get("parsed") is not None:
            data["parsed"] = ParsedResume.from_dict(data["parsed"])
        return cls(**data)


@dataclass
class ScreeningResult:
    """All candidates for one job description, best first.

    ``ner_used`` is False when any resume was parsed without the NER model, so
    its name and location were not masked before scoring.
    """

    job_description: str
    candidates: list[CandidateResult]
    top_k: int = 10
    is_stub: bool = False
    ner_used: bool = False

    @property
    def shortlist(self) -> list[CandidateResult]:
        """The top-K candidates (already sorted by rank)."""
        return self.candidates[: self.top_k]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScreeningResult:
        data = dict(data)
        data["candidates"] = [CandidateResult.from_dict(c) for c in data.get("candidates", [])]
        return cls(**data)
