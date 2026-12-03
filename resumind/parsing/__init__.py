"""Document parsing and entity extraction.

Owner: Ahmed

Will contain: text extraction from PDF/DOCX, cleaning, section splitting,
regex rules (email, phone, links, dates), the skills dictionary matcher,
and the NER models (BiLSTM-CRF baseline, fine-tuned BERT).

Public entry points (agreed interface, see docs/INTERFACES.md):
``parse(file) -> ParsedResume`` and ``parse_text(text) -> ParsedResume``.
``ParsedResume.to_dict()`` gives the plain ``dict`` form.
"""

from resumind.parsing.api import parse, parse_text

__all__ = ["parse", "parse_text"]
