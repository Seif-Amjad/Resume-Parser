"""Bias masking: hide personal details in a resume before it is scored.

Two layers:
1. values the parser found (name, email, phone, location, links, entities);
2. regex rules that work even when the parser missed something.

Every resume gets the same placeholder tokens ([NAME], [EMAIL], ...), so
they cannot make one candidate look different from another.
"""

import re

# Entity labels we hide, and the placeholder each one becomes.
ENTITY_PLACEHOLDERS = {
    "NAME": "[NAME]",
    "EMAIL": "[EMAIL]",
    "PHONE": "[PHONE]",
    "LOCATION": "[LOCATION]",
}

# "Label: value" fields that say who someone is, not what they can do.
PERSONAL_FIELDS = {
    "gender": "[GENDER]",
    "sex": "[GENDER]",
    "date of birth": "[AGE]",
    "birth date": "[AGE]",
    "d.o.b.": "[AGE]",
    "dob": "[AGE]",
    "age": "[AGE]",
    "marital status": "[MARITAL_STATUS]",
    "military status": "[MILITARY_STATUS]",
    "military service": "[MILITARY_STATUS]",
    "nationality": "[NATIONALITY]",
    "religion": "[RELIGION]",
    "address": "[LOCATION]",
}

PRONOUNS = {
    "he": "they",
    "she": "they",
    "him": "them",
    "his": "their",
    "her": "their",
    "hers": "theirs",
    "himself": "themselves",
    "herself": "themselves",
}

URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Spaces only (not newlines), so a phone never swallows the next line.
PHONE_CANDIDATE_RE = re.compile(r"\+?\(?\d[\d ().-]{7,}\d")
YEARS_OLD_RE = re.compile(r"\b\d{1,2}\s*(?:years?|yrs?)\s*old\b", re.IGNORECASE)
# Case-sensitive on purpose, so the verb "miss" is not removed.
# The next word starts with a capital, or is a placeholder like [NAME].
TITLE_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss)\.?\s+(?=[A-Z\[])")
PRONOUN_RE = re.compile(r"\b(?:he|she|him|his|her|hers|himself|herself)\b", re.IGNORECASE)

# A phone number has at least 9 digits; this keeps year ranges like "2018 - 2021".
MIN_PHONE_DIGITS = 9


def mask_resume(parsed):
    """Return the resume text of a ParsedResume with personal details hidden."""
    text = mask_entities(parsed.raw_text, parsed.entities)
    # Regex rules before known values, so emails and URLs are replaced whole
    # before name parts like "sara" could be replaced inside them.
    text = mask_patterns(text)
    text = mask_known_values(text, parsed)
    text = neutralise_pronouns(text)
    return text


def mask_entities(text, entities):
    """Replace NAME, EMAIL, PHONE and LOCATION entity spans with placeholders.

    Works from the end of the text backwards so earlier offsets stay valid.
    """
    to_mask = []
    for entity in entities:
        if entity.label in ENTITY_PLACEHOLDERS:
            to_mask.append(entity)
    to_mask.sort(key=get_start, reverse=True)

    last_start = len(text)
    for entity in to_mask:
        # Skip a span that overlaps one we already replaced (e.g. NER and regex found the same email).
        if entity.end > last_start:
            continue
        placeholder = ENTITY_PLACEHOLDERS[entity.label]
        text = text[: entity.start] + placeholder + text[entity.end :]
        last_start = entity.start
    return text


def get_start(entity):
    return entity.start


def mask_known_values(text, parsed):
    """Replace every place where the parser's personal fields appear in the text."""
    replacements = []
    if parsed.name:
        replacements.append((parsed.name, "[NAME]"))
        # Resumes often repeat just the first or last name.
        for part in parsed.name.split():
            if len(part) >= 2:
                replacements.append((part, "[NAME]"))
    if parsed.email:
        replacements.append((parsed.email, "[EMAIL]"))
    if parsed.phone:
        replacements.append((parsed.phone, "[PHONE]"))
    if parsed.location:
        replacements.append((parsed.location, "[LOCATION]"))
    for link in parsed.links:
        replacements.append((link, "[URL]"))

    for value, placeholder in replacements:
        text = replace_whole_word(text, value, placeholder)
    return text


def replace_whole_word(text, value, placeholder):
    """Replace value (ignoring case) only where it is a whole word, so "Ali" leaves "Alice" alone."""
    # Lookarounds instead of \b, because values like emails or "+20 ..." start or end with symbols.
    pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
    return re.sub(pattern, placeholder, text, flags=re.IGNORECASE)


def mask_patterns(text):
    """Hide URLs, emails, personal "Label: value" fields, phones, ages and titles with regex rules."""
    text = URL_RE.sub("[URL]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)

    for label, placeholder in PERSONAL_FIELDS.items():
        # Keep the label as written, replace the value up to the end of the line or a | or ; separator.
        pattern = r"\b(" + re.escape(label) + r")\s*:\s*[^|;\n]+"
        text = re.sub(pattern, r"\1: " + placeholder, text, flags=re.IGNORECASE)

    text = PHONE_CANDIDATE_RE.sub(replace_phone, text)
    text = YEARS_OLD_RE.sub("[AGE]", text)
    text = TITLE_RE.sub("", text)
    return text


def replace_phone(match):
    """Mask a phone-like match only if it has enough digits to be a phone number."""
    candidate = match.group()
    digits = 0
    for char in candidate:
        if char.isdigit():
            digits += 1
    if digits >= MIN_PHONE_DIGITS:
        return "[PHONE]"
    return candidate


def neutralise_pronouns(text):
    """Turn gendered pronouns into neutral ones: she -> they, his/her -> their, ..."""
    return PRONOUN_RE.sub(replace_pronoun, text)


def replace_pronoun(match):
    word = match.group()
    neutral = PRONOUNS[word.lower()]
    if word[0].isupper():
        neutral = neutral.capitalize()
    return neutral
