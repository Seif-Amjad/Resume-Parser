"""Hidden Markov Model (HMM) baseline for NER.

Owner: saif.

The hidden states are the BIO tags and the words are what we see. The model
is only counts from the training resumes, turned into probabilities:
    transition  how often each tag follows each other tag
    emission    how often each tag produces each word

The Viterbi algorithm then finds the most likely tag sequence for a resume.

Words seen fewer than min_count times in training are replaced by their
shape (e.g. "Capital" or "number"), so the model can also handle new words.
"""

import numpy as np

from resumind.parsing.ner_data import BIO_LABELS

SHAPES = ["<year>", "<number>", "<has digit>", "<symbol>", "<CAPS>", "<Capital>", "<lower>"]

# Extra row of the transition table: the tag before the first word.
START = len(BIO_LABELS)


def word_shape(word):
    """A rough description of a word, used when the word itself is rare or new."""
    if word.isdigit() and len(word) == 4:
        return "<year>"
    if word.isdigit():
        return "<number>"
    if any(character.isdigit() for character in word):
        return "<has digit>"
    if not word[0].isalpha():
        return "<symbol>"
    if word.isupper() and len(word) > 1:
        return "<CAPS>"
    if word[0].isupper():
        return "<Capital>"
    return "<lower>"


def build_vocabulary(token_lists, min_count):
    """Number every shape and every word seen at least min_count times."""
    counts = {}
    for tokens in token_lists:
        for word in tokens:
            counts[word] = counts.get(word, 0) + 1

    vocabulary = {}
    for shape in SHAPES:
        vocabulary[shape] = len(vocabulary)
    for word, count in counts.items():
        if count >= min_count:
            vocabulary[word] = len(vocabulary)
    return vocabulary


def word_ids(tokens, vocabulary):
    """The number of each word, or of its shape if the word is not in the vocabulary."""
    ids = []
    for word in tokens:
        if word in vocabulary:
            ids.append(vocabulary[word])
        else:
            ids.append(vocabulary[word_shape(word)])
    return ids


def is_allowed(previous, tag):
    """I-X may only follow B-X or I-X; every other tag can follow anything."""
    if not tag.startswith("I-"):
        return True
    return previous in ("B-" + tag[2:], tag)


def log_probabilities(counts, smoothing):
    """Turn each row of counts into log probabilities.

    Smoothing adds a little to every count, so an unseen pair is unlikely
    but not impossible.
    """
    smoothed = counts + smoothing
    return np.log(smoothed / smoothed.sum(axis=1, keepdims=True))


def train_hmm(token_lists, tag_lists, min_count=2, smoothing=0.1):
    """Count tags and words in the training resumes and return the model."""
    vocabulary = build_vocabulary(token_lists, min_count)
    transition_counts = np.zeros((len(BIO_LABELS) + 1, len(BIO_LABELS)))
    emission_counts = np.zeros((len(BIO_LABELS), len(vocabulary)))

    for tokens, tags in zip(token_lists, tag_lists):
        previous = START
        for word_id, tag in zip(word_ids(tokens, vocabulary), tags):
            tag_id = BIO_LABELS.index(tag)
            transition_counts[previous, tag_id] += 1
            emission_counts[tag_id, word_id] += 1
            previous = tag_id

    transition = log_probabilities(transition_counts, smoothing)
    for row, previous in enumerate(BIO_LABELS + ["START"]):
        for column, tag in enumerate(BIO_LABELS):
            if not is_allowed(previous, tag):
                transition[row, column] = -np.inf

    return {
        "vocabulary": vocabulary,
        "transition": transition,
        "emission": log_probabilities(emission_counts, smoothing),
    }


def predict_tags(tokens, model):
    """The most likely BIO tag for each word, found with the Viterbi algorithm."""
    if not tokens:
        return []
    transition = model["transition"]
    emission = model["emission"]
    ids = word_ids(tokens, model["vocabulary"])

    # best[t] = log probability of the best path so far that ends in tag t.
    best = transition[START] + emission[:, ids[0]]
    best_previous = []
    for word_id in ids[1:]:
        # Row = previous tag, column = next tag.
        paths = best[:, None] + transition[:START]
        best_previous.append(paths.argmax(axis=0))
        best = paths.max(axis=0) + emission[:, word_id]

    # Start from the best last tag and walk back to the first word.
    tag_id = int(best.argmax())
    path = [tag_id]
    for previous in reversed(best_previous):
        tag_id = int(previous[tag_id])
        path.append(tag_id)
    path.reverse()
    return [BIO_LABELS[tag_id] for tag_id in path]
