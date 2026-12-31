"""Evaluate the rules, the NER model and the hybrid parser on the held-out test split.

Run from the repository root, after scripts/train_ner.py:
    python scripts/eval_ner.py

The 21 test resumes were never read during training or epoch selection. They
were scored again after the parsing rules changed. Three systems are compared:

  - rules_only: regex rules + skills dictionary (no PHONE gold label exists)
  - ner_only: raw DistilBERT tags over all 10 DataTurks labels
  - hybrid: deterministic rules plus NER entities in NER_FIELDS; SKILL
    matches do not suppress overlapping NER spans, and the predicted spans are
    resolved with the same non-SKILL > SKILL convention as the gold BIO tags

Scores are strict entity-level (CoNLL) metrics computed from BIO tags over the
same tokens. The report, including focused NER-field and rule-field summaries,
is saved to results/ner_test.json (committed).
"""

import json
from pathlib import Path

import torch

from resumind.parsing.api import NER_FIELDS, RULE_FIELDS, extract_rules, merge_entities
from resumind.parsing.ner import bio_tags_to_entities, load_ner_model, predict_tags
from resumind.parsing.ner_data import DATASET_NAME, resolve_overlaps, spans_to_bio
from resumind.parsing.ner_metrics import ner_metrics

TEST_FILE = Path("data/processed/ner/test.jsonl")
MODEL_DIR = Path("models/ner")  # written by train_ner.py, git-ignored
RESULTS_FILE = Path("results/ner_test.json")  # committed

SYSTEMS = ("rules_only", "ner_only", "hybrid")
# PHONE is not scored: DataTurks has no PHONE gold label.
SCORED_RULE_FIELDS = ("EMAIL", "GRADUATION_YEAR", "YEARS_EXPERIENCE", "SKILL")


def load_documents(path):
    """Read BIO-tagged documents from one JSONL split."""
    documents = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))
    return documents


def without_phone(entities):
    """Entities that have a gold label in DataTurks."""
    kept = []
    for entity in entities:
        if entity.label != "PHONE":
            kept.append(entity)
    return kept


def to_spans(entities):
    """Character spans in the dict shape that spans_to_bio expects."""
    spans = []
    for entity in entities:
        spans.append({"start": entity.start, "end": entity.end, "label": entity.label})
    return spans


def text_tags(text, entities):
    """BIO tags over the text's tokens for a list of entities."""
    return spans_to_bio(text, to_spans(entities))


def resolved_tags(text, entities):
    """BIO tags after the non-SKILL > SKILL overlap rule used for the gold tags."""
    kept, _ = resolve_overlaps(to_spans(entities))
    return spans_to_bio(text, kept)


def keep_labels(tags, labels):
    """Mask every tag whose label is outside ``labels``."""
    kept = []
    for tag in tags:
        if tag != "O" and tag[2:] in labels:
            kept.append(tag)
        else:
            kept.append("O")
    return kept


def metrics_for_labels(true_sequences, predicted_sequences, labels):
    """Entity-level metrics restricted to one group of labels."""
    filtered_true = []
    for tags in true_sequences:
        filtered_true.append(keep_labels(tags, labels))
    filtered_predicted = []
    for tags in predicted_sequences:
        filtered_predicted.append(keep_labels(tags, labels))
    return ner_metrics(filtered_true, filtered_predicted)


def evaluate_documents(documents, tokenizer, model):
    """Gold tags and the tags of the three systems, in document order."""
    true_sequences = []
    predicted = {}
    for name in SYSTEMS:
        predicted[name] = []

    for document in documents:
        text = document["text"]
        true_sequences.append(document["tags"])

        rules = extract_rules(text)
        rules_tags = text_tags(text, without_phone(rules.entities))
        predicted["rules_only"].append(rules_tags)

        ner_tags = predict_tags(model, tokenizer, document["tokens"])
        predicted["ner_only"].append(ner_tags)

        ner_entities = bio_tags_to_entities(text, document["token_spans"], ner_tags)
        hybrid_entities = merge_entities(rules.entities, ner_entities)
        predicted["hybrid"].append(resolved_tags(text, without_phone(hybrid_entities)))

    return true_sequences, predicted


def make_report(documents, true_sequences, predicted, device):
    """The JSON report with overall, per-label and field-group scores."""
    report = {
        "dataset": DATASET_NAME,
        "test_documents": len(documents),
        "model_dir": MODEL_DIR.as_posix(),
        "device": device,
        "ner_fields": list(NER_FIELDS),
        "rule_fields": list(RULE_FIELDS),
        "note": (
            "Evaluation on the held-out test split: these 21 resumes were never "
            "seen during training or epoch selection. The test set was scored again after "
            "the parsing rules changed. PHONE is excluded because DataTurks has "
            "no PHONE gold label. DataTurks SKILL annotations are often paragraph-long, so "
            "exact-boundary SKILL F1 understates the deterministic skill-list extraction; "
            "SKILL matches are kept alongside overlapping NER entities, and predicted spans "
            "are resolved with the same non-SKILL > SKILL rule as the gold tags. DataTurks "
            "EMAIL annotations are mostly Indeed profile URLs rather than email addresses, so "
            "the regex EMAIL extraction finds none of them."
        ),
    }

    for name in SYSTEMS:
        report[name] = ner_metrics(true_sequences, predicted[name])

    report["ner_routed_fields"] = {}
    report["rule_routed_fields"] = {}
    for name in SYSTEMS:
        report["ner_routed_fields"][name] = metrics_for_labels(
            true_sequences, predicted[name], NER_FIELDS
        )
        report["rule_routed_fields"][name] = metrics_for_labels(
            true_sequences, predicted[name], SCORED_RULE_FIELDS
        )
    return report


def print_results(report):
    print()
    print(f"{'system (held-out test)':24} {'precision':>9} {'recall':>9} {'micro-F1':>9} {'macro-F1':>9}")
    for name in SYSTEMS:
        result = report[name]
        print(
            f"{name:24} {result['precision']:>9.3f} {result['recall']:>9.3f} "
            f"{result['micro_f1']:>9.3f} {result['macro_f1']:>9.3f}"
        )

    print()
    print(f"{'micro-F1 by field group':24} {'NER fields':>10} {'rule fields':>12}")
    for name in SYSTEMS:
        ner_f1 = report["ner_routed_fields"][name]["micro_f1"]
        rule_f1 = report["rule_routed_fields"][name]["micro_f1"]
        print(f"{name:24} {ner_f1:>10.3f} {rule_f1:>12.3f}")

    print()
    print("Per-label entity scores")
    for name in SYSTEMS:
        print()
        print(name)
        print(f"  {'label':18} {'precision':>9} {'recall':>9} {'f1':>9} {'support':>8}")
        for label, scores in report[name]["per_label"].items():
            print(
                f"  {label:18} {scores['precision']:>9.3f} {scores['recall']:>9.3f} "
                f"{scores['f1']:>9.3f} {scores['support']:>8.0f}"
            )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    documents = load_documents(TEST_FILE)
    print(f"Held-out test documents: {len(documents)}")

    tokenizer, model = load_ner_model(str(MODEL_DIR))
    model.to(device)

    true_sequences, predicted = evaluate_documents(documents, tokenizer, model)
    report = make_report(documents, true_sequences, predicted, device)

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_results(report)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
