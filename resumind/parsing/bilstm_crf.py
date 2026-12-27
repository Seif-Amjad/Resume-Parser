"""BiLSTM-CRF tagger for NER, trained from scratch on the resume dataset.

  1. Each word becomes a learned word vector, joined with a vector of its
     spelling (a small character BiLSTM) and a flag for "first word of a line".
     DistilBERT gets the words alone, so the flag is extra information.
  2. A BiLSTM reads the whole resume in both directions and scores every BIO
     tag for every word.
  3. A CRF layer adds a score for each pair of neighbouring tags, so the best
     tag sequence is chosen for the whole resume and not word by word.

The design follows Lample et al. (2016), "Neural Architectures for Named
Entity Recognition". An LSTM has no 512-token limit, so a resume is read in
one piece and needs no sliding windows. Resumes go through the model one at a
time, so there is no padding between them.
"""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from resumind.parsing.bilstm_vocab import (
    PADDING_ID,
    blocked_starts,
    blocked_transitions,
    character_ids,
    line_starts,
    word_ids,
)
from resumind.parsing.ner import bio_tags_to_entities
from resumind.parsing.ner_data import BIO_LABELS, tokenize_with_spans

DEFAULT_MODEL_FILE = "models/bilstm_crf/model.pt"  # written by scripts/train_bilstm_crf.py
WORD_SIZE = 100
CHARACTER_SIZE = 25
LINE_SIZE = 5
BLOCKED_SCORE = -10000.0  # makes an invalid tag pair practically impossible


class BiLstmCrf(nn.Module):
    """Word, spelling and line features -> BiLSTM -> tag scores -> CRF."""

    def __init__(self, vocabulary, characters, hidden_size=100, dropout=0.5):
        super().__init__()
        self.vocabulary = vocabulary
        self.characters = characters
        self.hidden_size = hidden_size

        self.word_vectors = nn.Embedding(len(vocabulary), WORD_SIZE, padding_idx=PADDING_ID)
        self.character_vectors = nn.Embedding(len(characters), CHARACTER_SIZE, padding_idx=PADDING_ID)
        self.character_lstm = nn.LSTM(
            CHARACTER_SIZE, CHARACTER_SIZE, batch_first=True, bidirectional=True
        )
        self.line_vectors = nn.Embedding(2, LINE_SIZE)

        input_size = WORD_SIZE + 2 * CHARACTER_SIZE + LINE_SIZE
        self.word_lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.tag_scores = nn.Linear(2 * hidden_size, len(BIO_LABELS))

        # CRF scores: transitions[previous][tag], and one score per first tag.
        self.transitions = nn.Parameter(torch.zeros(len(BIO_LABELS), len(BIO_LABELS)))
        self.starts = nn.Parameter(torch.zeros(len(BIO_LABELS)))
        # Fixed BIO rules, moved to the GPU with the model but not saved with it.
        blocked_pairs = torch.tensor(blocked_transitions())
        self.register_buffer("blocked_pairs", blocked_pairs, persistent=False)
        self.register_buffer("blocked_starts", torch.tensor(blocked_starts()), persistent=False)

    def spelling_vectors(self, tokens):
        """One vector per word: the last state of the character LSTM in each direction."""
        # Resumes repeat words a lot, so each distinct word is read once.
        distinct = sorted(set(tokens))
        position = {}
        rows = []
        for index, word in enumerate(distinct):
            position[word] = index
            rows.append(torch.tensor(character_ids(word, self.characters)))
        lengths = torch.tensor([len(row) for row in rows])

        padded = pad_sequence(rows, batch_first=True, padding_value=PADDING_ID)
        vectors = self.character_vectors(padded.to(self.transitions.device))
        packed = pack_padded_sequence(vectors, lengths, batch_first=True, enforce_sorted=False)
        _, (last_states, _) = self.character_lstm(packed)
        spelling = torch.cat([last_states[0], last_states[1]], dim=1)
        return spelling[[position[word] for word in tokens]]

    def forward(self, tokens, starts_of_line):
        """Score of every tag for every word of one resume: (words, tags)."""
        device = self.transitions.device
        words = self.word_vectors(torch.tensor(word_ids(tokens, self.vocabulary), device=device))
        lines = self.line_vectors(torch.tensor(starts_of_line, device=device))
        features = torch.cat([words, self.spelling_vectors(tokens), lines], dim=1)

        states, _ = self.word_lstm(self.dropout(features).unsqueeze(0))
        return self.tag_scores(self.dropout(states.squeeze(0)))

    def crf_scores(self):
        """Transition and start scores with the invalid BIO moves blocked."""
        transitions = self.transitions.masked_fill(self.blocked_pairs, BLOCKED_SCORE)
        starts = self.starts.masked_fill(self.blocked_starts, BLOCKED_SCORE)
        return transitions, starts

    def loss(self, scores, tag_ids):
        """Negative log probability of the gold tag sequence, per word.

        The probability is exp(score of the gold path) / sum of exp(score) over
        all paths; the forward algorithm gives that sum without listing them.
        """
        transitions, starts = self.crf_scores()
        gold = starts[tag_ids[0]] + scores.gather(1, tag_ids.unsqueeze(1)).sum()
        gold = gold + transitions[tag_ids[:-1], tag_ids[1:]].sum()

        # total[t] = log of the summed scores of all paths so far that end in tag t.
        rows = scores.unbind(0)
        total = starts + rows[0]
        for row in rows[1:]:
            total = torch.logsumexp(total.unsqueeze(1) + transitions, dim=0) + row
        return (torch.logsumexp(total, dim=0) - gold) / len(tag_ids)

    def best_path(self, scores):
        """Tag ids of the highest-scoring valid sequence (Viterbi algorithm)."""
        transitions, starts = self.crf_scores()
        rows = scores.unbind(0)
        best = starts + rows[0]
        best_previous = []
        for row in rows[1:]:
            values, previous = (best.unsqueeze(1) + transitions).max(dim=0)
            best_previous.append(previous.tolist())
            best = values + row

        # Start from the best last tag and walk back to the first word.
        path = [int(best.argmax())]
        for previous in reversed(best_previous):
            path.append(previous[path[-1]])
        path.reverse()
        return path


def predict_tags(model, tokens, starts_of_line):
    """One BIO tag per token of a resume."""
    if not tokens:
        return []
    model.eval()
    with torch.no_grad():
        path = model.best_path(model(tokens, starts_of_line))
    return [BIO_LABELS[tag_id] for tag_id in path]


def predict_entities(text, model):
    """Entities found in text by the tagger."""
    tokens = []
    token_spans = []
    for token, start, end in tokenize_with_spans(text):
        tokens.append(token)
        token_spans.append((start, end))

    tags = predict_tags(model, tokens, line_starts(text, token_spans))
    return bio_tags_to_entities(text, token_spans, tags)


def save_model(model, path=DEFAULT_MODEL_FILE):
    """Save the weights together with the vocabularies they belong to."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vocabulary": model.vocabulary,
            "characters": model.characters,
            "hidden_size": model.hidden_size,
            "weights": model.state_dict(),
        },
        path,
    )


def load_model(path=DEFAULT_MODEL_FILE):
    """Load a tagger saved by save_model."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = BiLstmCrf(saved["vocabulary"], saved["characters"], hidden_size=saved["hidden_size"])
    model.load_state_dict(saved["weights"])
    model.eval()
    return model
