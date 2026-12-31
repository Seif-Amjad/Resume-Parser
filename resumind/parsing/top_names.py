"""Find a name that is not on the first line of the resume.

Every training resume of the LSTM that has a name starts with it, so the LSTM
misses a name below "Curriculum Vitae", a job title or contact details. Here
the first lines are checked one by one. When a line looks like a name, the
LSTM reads the resume again from that line, so the name comes first again.
"""

import re

from resumind.masking import GLUED_HEADING_RE
from resumind.schema import Entity

MAX_TOP_LINES = 5
MAX_CHARACTERS = 1500  # how much of the resume is read again from each line

# Two to five words of letters, like "Sara Ali" or "Mary-Jane O'Neil".
WORD = r"[^\W\d_][\w.'’-]*"
NAME_LINE_RE = re.compile(rf"{WORD}(?:[ \t]+{WORD}){{1,4}}")
# What can follow a name on the same line: "Sara Ali - Data Analyst", "Sara Ali | Cairo".
SEPARATOR_RE = re.compile(r"\s+[-–—•]\s+|\s*[|,]\s*")
SMALL_NAME_WORDS = {"al", "bin", "da", "de", "del", "el", "ibn", "van", "von"}

# A line with one of these words is a heading or a job title, not a name.
NOT_NAME_WORDS = set(
    """
    about address application bio career contact curriculum cv data details education email
    employment experience highlights history information mobile objective overview personal phone
    portfolio profile qualifications resume résumé skills statement summary vitae work
    accountant administrator advisor agent analyst architect assistant associate attendant chef
    clerk consultant coordinator designer developer director engineer executive instructor intern
    lead leader manager nurse officer operator owner president programmer representative scientist
    specialist supervisor teacher technician tester trainer
    bank business candidate customer development engineering finance financial hr java junior
    marketing network oracle professional project python sales sap senior service software support
    system systems team technical test web
    """.split()
)


def has_not_name_word(line):
    for word in re.findall(r"\w+", line.lower()):
        if word in NOT_NAME_WORDS:
            return True
    return False


def looks_like_name(line):
    """True for two to five capitalised words that are not a heading or a job title."""
    if not NAME_LINE_RE.fullmatch(line) or has_not_name_word(line):
        return False
    # "SkillsTableau Desktop": a heading stuck to the next word.
    if GLUED_HEADING_RE.search(line):
        return False
    for word in line.split():
        if not word[0].isupper() and word not in SMALL_NAME_WORDS:
            return False
    return True


def top_lines(text):
    """(start, line) for the first lines with text, without anything after a separator."""
    lines = []
    start = 0
    for line in text.split("\n"):
        if line.strip():
            line_start = start + len(line) - len(line.lstrip())
            lines.append((line_start, SEPARATOR_RE.split(line.strip())[0]))
        if len(lines) == MAX_TOP_LINES:
            break
        start += len(line) + 1
    return lines


def starts_with_name(entities):
    for entity in entities:
        if entity.label == "NAME" and entity.start == 0:
            return True
    return False


def entity_start(entity):
    return entity.start


def without_span(entities, start, end):
    """The entities that do not touch text[start:end]."""
    return [entity for entity in entities if entity.end <= start or entity.start >= end]


def without_headings(entities):
    """The entities, except headings and job titles taken for a name."""
    return [e for e in entities if e.label != "NAME" or not has_not_name_word(e.text)]


def find_with_top_names(text, find_entities):
    """Entities from find_entities, with the names in the first lines corrected."""
    entities = find_entities(text)
    names = []
    for start, line in top_lines(text):
        if not looks_like_name(line):
            continue
        if starts_with_name(find_entities(text[start:start + MAX_CHARACTERS])):
            # The whole line is the name: the LSTM often stops after two words.
            # A second one may be a headline ("Machine Learning"). "regex" tells the
            # masking to hide it on its own line only.
            source = "regex" if names else "ner"
            end = start + len(line)
            names.append(Entity(text=line, label="NAME", start=start, end=end, source=source))

    # Without a better name, keep what the LSTM found: hiding too much is safer than too little.
    if not names:
        return entities
    entities = without_headings(entities)
    for name in names:
        entities = without_span(entities, name.start, name.end)
    return sorted(entities + names, key=entity_start)
