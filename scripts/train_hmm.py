"""Train the HMM NER baseline and compare it with DistilBERT.

Run from the repository root, after scripts/prepare_ner_data.py:
    python scripts/train_hmm.py

  1. Train on the train resumes with several settings.
  2. Keep the setting with the best micro-F1 on validation.
  3. Score that one model on the 21 test resumes.

Scores are strict entity-level, over all 10 labels, the same as "ner_only"
in results/ner_test.json. Saves results/hmm_ner.json.
"""

import json
from pathlib import Path

from resumind.parsing.hmm import predict_tags, train_hmm
from resumind.parsing.ner_data import DATASET_NAME
from resumind.parsing.ner_metrics import ner_metrics

DATA_DIR = Path("data/processed/ner")
DISTILBERT_FILE = Path("results/ner_test.json")
RESULTS_FILE = Path("results/hmm_ner.json")

MIN_COUNTS = [2, 3, 5, 10]
SMOOTHINGS = [0.001, 0.01, 0.1, 1.0]


def load_split(name):
    """The words and the gold tags of every resume in one split."""
    token_lists = []
    tag_lists = []
    with open(DATA_DIR / f"{name}.jsonl", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)
            token_lists.append(document["tokens"])
            tag_lists.append(document["tags"])
    return token_lists, tag_lists


def evaluate(model, token_lists, tag_lists):
    predicted = []
    for tokens in token_lists:
        predicted.append(predict_tags(tokens, model))
    return ner_metrics(tag_lists, predicted)


def tune(train, val):
    """Try every setting on validation. Returns the best model, its setting and all scores."""
    best_model = None
    best_setting = None
    tried = []
    for min_count in MIN_COUNTS:
        for smoothing in SMOOTHINGS:
            model = train_hmm(*train, min_count=min_count, smoothing=smoothing)
            metrics = evaluate(model, *val)
            setting = {
                "min_count": min_count,
                "smoothing": smoothing,
                "micro_f1": metrics["micro_f1"],
                "macro_f1": metrics["macro_f1"],
            }
            print(setting)
            tried.append(setting)
            if best_setting is None or setting["micro_f1"] > best_setting["micro_f1"]:
                best_model = model
                best_setting = setting
    return best_model, best_setting, tried


def print_comparison(hmm, distilbert):
    print(f"\n{'test F1':20} {'HMM':>8} {'DistilBERT':>11}")
    for label in hmm["per_label"]:
        hmm_f1 = hmm["per_label"][label]["f1"]
        distilbert_f1 = distilbert["per_label"][label]["f1"]
        print(f"{label:20} {hmm_f1:>8.3f} {distilbert_f1:>11.3f}")
    for name in ("micro_f1", "macro_f1"):
        print(f"{name:20} {hmm[name]:>8.3f} {distilbert[name]:>11.3f}")


def main():
    train = load_split("train")
    val = load_split("val")
    model, best_setting, tried = tune(train, val)
    print("Best on validation:", best_setting)

    test = load_split("test")
    test_metrics = evaluate(model, *test)
    report = {
        "dataset": DATASET_NAME,
        "documents": {"train": len(train[0]), "val": len(val[0]), "test": len(test[0])},
        "note": "The setting was picked on validation by micro-F1; test was scored once.",
        "best_setting": best_setting,
        "validation": evaluate(model, *val),
        "test": test_metrics,
        "tried": tried,
    }
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    distilbert = json.loads(DISTILBERT_FILE.read_text(encoding="utf-8"))["ner_only"]
    print_comparison(test_metrics, distilbert)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
