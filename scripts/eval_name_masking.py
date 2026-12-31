"""Compare the LSTM and DistilBERT at finding the names and locations we have to hide.

Run from the repository root, with both models in models/:
    python scripts/eval_name_masking.py

For masking, a missed name is worse than one extra hidden word, so this
reports recall, on validation only:
  1. NER validation resumes: the share of names and locations found exactly,
     the share of their words found, and how many other words were marked.
  2. Fit validation resumes with a name added (the same names as the fairness
     test), on the first line or below another line: how often the whole name is
     found, and how often the line above is taken for a name.

"LSTM alone" is the model by itself, "LSTM" is what screen() uses: the model
plus a check of the first lines (resumind/parsing/top_names.py).

Saves results/name_masking.json.
"""

import json
from functools import partial
from pathlib import Path

import pandas as pd

from resumind.model_loading import load_ner_predictor
from resumind.parsing import bilstm_crf
from resumind.parsing.cleaner import clean_text
from resumind.parsing.ner import load_ner_model, predict_entities
from resumind.ranking.fairness import NAME_PAIRS

NER_FILE = Path("data/processed/ner/val.jsonl")
FIT_FILE = Path("data/processed/fit/validation.parquet")
RESULTS_FILE = Path("results/name_masking.json")  # committed
LABELS = ("NAME", "LOCATION")
EVERY_NTH_RESUME = 3  # 101 of the 303 resumes, to keep the script short

# The names of the fairness test, then longer names and names in other styles.
NAMES = []
for pair in NAME_PAIRS:
    NAMES += pair
NAMES += [
    "Fatma El Sayed",
    "José García",
    "Nguyen Thi Hoa",
    "Mary-Jane O'Neil",
    "Omar bin Khaled",
    "PRIYA SHARMA",
    "Chen Wei",
    "Aleksandra Nowak",
]
# "Oceanic Consultants" and "Yoga Therapist" are not in the word list of top_names.py.
LINES_ABOVE = [
    "",
    "Curriculum Vitae",
    "Civil Engineer",
    "Oceanic Consultants",
    "Yoga Therapist",
    "someone@mail.com | +20 100 555 7788",
    "Alexandria, Egypt",
]


def load_lstm():
    """The LSTM alone, without the check of the first lines that screen() adds."""
    return partial(bilstm_crf.predict_entities, model=bilstm_crf.load_model())


def load_distilbert():
    """DistilBERT as a function text -> entities, on the GPU if there is one."""
    import torch

    tokenizer, model = load_ner_model("models/ner")
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    return partial(predict_entities, model=model, tokenizer=tokenizer)


def is_inside(position, spans):
    for start, end in spans:
        if start <= position < end:
            return True
    return False


def label_recall(documents, predictions, label):
    """Recall for one label, for whole entities and for single words."""
    entities = 0
    entities_found = 0
    words = 0
    words_found = 0
    extra_words = 0
    for document, predicted in zip(documents, predictions):
        gold_spans = []
        for entity in document["entities"]:
            if entity["label"] == label:
                gold_spans.append((entity["start"], entity["end"]))
        found_spans = []
        for entity in predicted:
            if entity.label == label:
                found_spans.append((entity.start, entity.end))

        entities += len(gold_spans)
        for span in gold_spans:
            if span in found_spans:
                entities_found += 1
        for start, _ in document["token_spans"]:
            in_gold = is_inside(start, gold_spans)
            in_found = is_inside(start, found_spans)
            if in_gold:
                words += 1
            if in_gold and in_found:
                words_found += 1
            if in_found and not in_gold:
                extra_words += 1

    return {
        "entities": entities,
        "entity_recall": round(entities_found / entities, 4),
        "words": words,
        "word_recall": round(words_found / words, 4),
        "extra_words_marked": extra_words,
    }


def moved_names_found(resumes, find_entities, line_above):
    """How often the whole name is found with this line above it, and the line itself taken for a name."""
    found = 0
    line_marked = 0
    for i, resume in enumerate(resumes):
        name = NAMES[i % len(NAMES)]
        text = clean_text(f"{line_above}\n{name}\n\n{resume}")
        name_start = text.index(name)
        spans = []
        for entity in find_entities(text):
            if entity.label == "NAME":
                spans.append((entity.start, entity.end))

        # The first and last character are enough: a name is at most two spans here.
        if is_inside(name_start, spans) and is_inside(name_start + len(name) - 1, spans):
            found += 1
        if line_above and is_inside(0, spans):
            line_marked += 1
    return {"names_added": len(resumes), "names_found": found, "line_marked_as_name": line_marked}


def main():
    documents = []
    for line in NER_FILE.read_text(encoding="utf-8").splitlines():
        documents.append(json.loads(line))
    resumes = list(pd.read_parquet(FIT_FILE)["resume"].unique())

    results = {}
    systems = [
        ("LSTM alone", load_lstm()),
        ("LSTM", load_ner_predictor()),
        ("DistilBERT", load_distilbert()),
    ]
    for name, find_entities in systems:
        predictions = []
        for document in documents:
            predictions.append(find_entities(document["text"]))
        results[name] = {}
        for label in LABELS:
            results[name][label] = label_recall(documents, predictions, label)
        results[name]["line above the name"] = {}
        for line in LINES_ABOVE:
            row = moved_names_found(resumes[::EVERY_NTH_RESUME], find_entities, line)
            results[name]["line above the name"][line or "(none)"] = row

    print(f"{'model':12} {'label':10} {'entity recall':>14} {'word recall':>12} {'extra words':>12}")
    for name, result in results.items():
        for label in LABELS:
            row = result[label]
            print(f"{name:12} {label:10} {row['entity_recall']:>14.3f} {row['word_recall']:>12.3f} "
                  f"{row['extra_words_marked']:>12}")
    for name, result in results.items():
        for line, row in result["line above the name"].items():
            print(f"{name:12} {line:36} name found {row['names_found']:>4} of {row['names_added']}, "
                  f"line marked as a name {row['line_marked_as_name']:>4}")

    report = {
        "split": f"validation ({len(documents)} NER resumes, {len(resumes)} fit resumes)",
        "note": "Recall of the NER models alone, before the masking rules. The LSTM gets a line-start "
                "flag, DistilBERT does not. Names were added to every third fit resume.",
        "results": results,
    }
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
