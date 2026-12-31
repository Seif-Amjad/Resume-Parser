"""Bias masking: hide personal details in a resume before it is scored.

Two layers:
1. values the parser found (name, email, phone, location, links, entities);
2. regex rules that work even when the parser missed something.

Every resume gets the same placeholder tokens ([NAME], [EMAIL], ...), so
they cannot make one candidate look different from another.
"""

import re

from resumind.parsing.skills import extract_skills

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
# "He's" / "She’s" first (straight or curly apostrophe), then single pronouns.
PRONOUN_RE = re.compile(
    r"\b(?:he|she)['’]s\b|\b(?:he|she|him|his|her|hers|himself|herself)\b",
    re.IGNORECASE,
)
YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d\d\s*[-–]\s*(?:19|20)\d\d\b")
DATE_RE = re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b")

# A heading stuck to the next word ("SummaryLogical Data Analyst"), which NER can take for a name.
GLUED_HEADING_RE = re.compile(
    r"\b(?:Summary|Profile|Overview|Objective|Highlights|Experience|Skills|Statement|Focus|"
    r"Education|Qualifications)(?=[A-Z0-9])"
)

# "Name: Ahmed Hassan" at the start of a line, but not "Project Name:" or "Company Name:".
# Takes up to six words, and stops before the next label ("Name: Ahmed Hassan Email: ...").
NAME_WORD = r"[^\W\d_][\w.'’-]*"
NAME_FIELD_RE = re.compile(
    rf"^[ \t]*(?:full[ \t]+|candidate[ \t]+)?name[ \t]*:[ \t]*"
    rf"({NAME_WORD}(?:[ \t]+{NAME_WORD}){{0,5}})(?![\w.'’-]*[ \t]*:)",
    re.IGNORECASE | re.MULTILINE,
)

# "Cairo, Egypt" or "New York, NY 10001": one part of a contact line, between separators.
PLACE_WORDS = r"[A-Z][\w.'’-]*(?:[ \t]+[A-Z][\w.'’-]*){0,2}"
PLACE_RE = re.compile(rf"{PLACE_WORDS},[ \t]*{PLACE_WORDS}(?:[ \t]+\d{{4,6}})?")
SEPARATOR_RE = re.compile(r"([ \t]*[|•·;][ \t]*)")
MAX_CONTACT_LINE = 150  # some resumes are one very long line, which is not a contact line

# A phone number has 9 to 15 digits (15 is the international maximum).
MIN_PHONE_DIGITS = 9
MAX_PHONE_DIGITS = 15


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
    """Replace NAME, EMAIL, PHONE and LOCATION entity spans with placeholders."""
    spans = merge_spans(entities)
    # Replace from the end backwards so earlier offsets stay valid.
    for start, end, label in reversed(spans):
        text = text[:start] + ENTITY_PLACEHOLDERS[label] + text[end:]
    return text


def is_field_label(text):
    """True for a label like "Gender", which NER can take for a name.

    Hiding the label would stop the "Gender: Male" rule from finding the value.
    """
    return text.strip(" :").lower() in PERSONAL_FIELDS


def merge_spans(entities):
    """Return [start, end, label] spans of personal entities, sorted, with overlapping spans merged.

    Merging means the outer or longer span always wins, so no part of a name or address leaks.
    """
    to_mask = []
    for entity in entities:
        if entity.label in ENTITY_PLACEHOLDERS and not is_field_label(entity.text):
            to_mask.append(entity)
    to_mask.sort(key=start_then_longest)

    spans = []
    for entity in to_mask:
        if spans and entity.start < spans[-1][1]:
            # Overlaps the previous span: grow that span instead of adding a new one.
            spans[-1][1] = max(spans[-1][1], entity.end)
        else:
            spans.append([entity.start, entity.end, entity.label])
    return spans


def start_then_longest(entity):
    """Sort key: by start, and the longest span first when two spans start together."""
    return (entity.start, -entity.end)


def known_names(parsed):
    """Every different name from the parser or a "Name: ..." line, to hide wherever it appears.

    Field labels are left out, and so are glued headings and headlines: those are hidden where
    they were found, but repeating "Data" or "Analyst" would wipe real skills from the resume.
    """
    found = [parsed.name]
    for entity in parsed.entities:
        # A "regex" name is a second line that looks like a name, maybe a headline.
        if entity.label == "NAME" and entity.source != "regex":
            found.append(entity.text)
    found += NAME_FIELD_RE.findall(parsed.raw_text)

    names = []
    for name in found:
        if not name or name in names or is_field_label(name) or GLUED_HEADING_RE.search(name):
            continue
        names.append(name)
    return names


def mask_name(text, name):
    """Hide a name, and its first or last name alone, everywhere in the text."""
    text = replace_whole_word(text, name, "[NAME]")
    # Match a single part only as written or in capitals, so names like "An" or
    # "Will" leave "an" and "will" alone.
    for part in name.split():
        # Skip initials, and small words inside a name ("Omar bin Khaled").
        if len(part) < 2 or (part.islower() and not name.islower()):
            continue
        text = replace_whole_word(text, part, "[NAME]", ignore_case=False)
        text = replace_whole_word(text, part.upper(), "[NAME]", ignore_case=False)
    return text


def mask_known_values(text, parsed):
    """Replace every place where the parser's personal fields appear in the text."""
    for name in known_names(parsed):
        text = mask_name(text, name)

    replacements = []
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


def replace_whole_word(text, value, placeholder, ignore_case=True):
    """Replace value only where it is a whole word, so "Ali" leaves "Alice" alone."""
    # Lookarounds instead of \b, because values like emails or "+20 ..." start or end with symbols.
    pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
    if ignore_case:
        return re.sub(pattern, placeholder, text, flags=re.IGNORECASE)
    return re.sub(pattern, placeholder, text)


def mask_patterns(text):
    """Hide URLs, emails, personal "Label: value" fields, phones, ages and titles with regex rules."""
    text = URL_RE.sub("[URL]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)

    for label, placeholder in PERSONAL_FIELDS.items():
        # Keep the label as written, replace the value up to the end of the line or a | or ; separator.
        # The value must be on the same line and not already a placeholder ("Email Address: [EMAIL]").
        pattern = r"\b(" + re.escape(label) + r")[ \t]*:[ \t]*(?![ \t\[])[^|;\n]+"
        text = re.sub(pattern, r"\1: " + placeholder, text, flags=re.IGNORECASE)

    text = PHONE_CANDIDATE_RE.sub(replace_phone, text)
    text = mask_contact_places(text)
    text = YEARS_OLD_RE.sub("[AGE]", text)
    text = TITLE_RE.sub("", text)
    return text


def mask_contact_places(text):
    """Hide "City, Country" on a line with an email or phone, where the LSTM often misses it."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if len(line) > MAX_CONTACT_LINE or ("[EMAIL]" not in line and "[PHONE]" not in line):
            continue
        parts = SEPARATOR_RE.split(line)
        for j, part in enumerate(parts):
            # "Python, Java" looks like a place too, so parts with a known skill are kept.
            if PLACE_RE.fullmatch(part.strip()) and not extract_skills(part)[0]:
                parts[j] = part.replace(part.strip(), "[LOCATION]")
        lines[i] = "".join(parts)
    return "\n".join(lines)


def replace_phone(match):
    """Mask a phone-like match only if it really looks like a phone number."""
    candidate = match.group()
    # Dates and year ranges can look like phones, e.g. "2018 - 2021 (3" or "01.05.2020".
    if YEAR_RANGE_RE.search(candidate) or DATE_RE.search(candidate):
        return candidate

    digits = 0
    for char in candidate:
        if char.isdigit():
            digits += 1
    if MIN_PHONE_DIGITS <= digits <= MAX_PHONE_DIGITS:
        return "[PHONE]"
    return candidate


def neutralise_pronouns(text):
    """Turn gendered pronouns into neutral ones: she -> they, his/her -> their, ..."""
    return PRONOUN_RE.sub(replace_pronoun, text)


def replace_pronoun(match):
    word = match.group()
    if "'" in word or "’" in word:
        neutral = "they're"
    else:
        neutral = PRONOUNS[word.lower()]
    if word[0].isupper():
        neutral = neutral.capitalize()
    return neutral
