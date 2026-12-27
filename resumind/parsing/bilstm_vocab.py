"""Word and character numbering for the BiLSTM-CRF tagger.

Kept separate from bilstm_crf.py so these helpers work without torch, which
CI does not install.
"""

from resumind.parsing.ner_data import BIO_LABELS

PADDING_ID = 0
UNKNOWN_ID = 1
MAX_WORD_LENGTH = 20  # characters read per word


def build_vocabulary(token_lists, min_count=2):
    """Number every word seen at least min_count times in training.

    Rarer words share UNKNOWN_ID, so the model also learns how to treat words
    it has never seen.
    """
    counts = {}
    for tokens in token_lists:
        for word in tokens:
            counts[word] = counts.get(word, 0) + 1

    vocabulary = {"<pad>": PADDING_ID, "<unk>": UNKNOWN_ID}
    for word, count in counts.items():
        if count >= min_count:
            vocabulary[word] = len(vocabulary)
    return vocabulary


def build_characters(token_lists):
    """Number every character used in the training words."""
    characters = {"<pad>": PADDING_ID, "<unk>": UNKNOWN_ID}
    for tokens in token_lists:
        for word in tokens:
            for character in word:
                if character not in characters:
                    characters[character] = len(characters)
    return characters


def word_ids(tokens, vocabulary):
    """The number of each word, or UNKNOWN_ID if it is not in the vocabulary."""
    ids = []
    for word in tokens:
        ids.append(vocabulary.get(word, UNKNOWN_ID))
    return ids


def character_ids(word, characters):
    """The numbers of a word's first MAX_WORD_LENGTH characters."""
    ids = []
    for character in word[:MAX_WORD_LENGTH]:
        ids.append(characters.get(character, UNKNOWN_ID))
    return ids


def can_follow(previous, tag):
    """I-X may only follow B-X or I-X; every other tag can follow anything.

    ``previous`` is None at the start of a resume.
    """
    if not tag.startswith("I-"):
        return True
    return previous in ("B-" + tag[2:], tag)


def blocked_transitions():
    """Table of [previous tag][tag] that is True where the pair breaks BIO."""
    table = []
    for previous in BIO_LABELS:
        row = []
        for tag in BIO_LABELS:
            row.append(not can_follow(previous, tag))
        table.append(row)
    return table


def blocked_starts():
    """True for every tag that cannot be the first tag of a resume."""
    row = []
    for tag in BIO_LABELS:
        row.append(not can_follow(None, tag))
    return row


def line_starts(text, token_spans):
    """1 for each token that opens a new line of the resume, 0 for the rest."""
    starts = []
    previous_end = 0
    for start, end in token_spans:
        if previous_end == 0 or "\n" in text[previous_end:start]:
            starts.append(1)
        else:
            starts.append(0)
        previous_end = end
    return starts
