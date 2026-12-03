"""Document parsing and entity extraction.

Owner: Ahmed

Will contain: text extraction from PDF/DOCX, cleaning, section splitting,
regex rules (email, phone, links, dates), the skills dictionary matcher,
and the NER models (BiLSTM-CRF baseline, fine-tuned BERT).

Public entry point (agreed interface): ``parse(file) -> dict``.
"""
