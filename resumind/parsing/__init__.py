"""Document parsing and entity extraction.

Owner: Ahmed

Text extraction from PDF/DOCX, cleaning, section splitting, regex rules
(email, phone, links, dates), the skills dictionary matcher, and the
DistilBERT NER model with hybrid entity fusion.

Public entry points (agreed interface, see docs/INTERFACES.md):
``parse(file) -> ParsedResume`` and ``parse_text(text) -> ParsedResume``.
Both take ``use_ner=False`` by default; ``parse_text`` takes
``use_ner=True`` to add the NER fields. ``merge_entities`` combines the
deterministic and NER entity lists, and ``extract_rules`` returns the
deterministic output on its own.
``ParsedResume.to_dict()`` gives the plain ``dict`` form.
"""

from resumind.parsing.api import (
    NER_FIELDS,
    RULE_FIELDS,
    RuleOutput,
    extract_rules,
    merge_entities,
    parse,
    parse_text,
)

__all__ = [
    "NER_FIELDS",
    "RULE_FIELDS",
    "RuleOutput",
    "extract_rules",
    "merge_entities",
    "parse",
    "parse_text",
]
