"""Tests for the fairness swap test helpers."""

import pytest

from resumind.model_loading import load_ner_predictor
from resumind.ranking.cross_encoder import mask_text
from resumind.ranking.fairness import (
    NAME_PAIRS,
    change_summary,
    make_versions,
    rank_changes,
    swap_gender_words,
)

RESUME = "She built Python APIs. Her team shipped them with Django."


def test_swap_gender_words_keeps_capitals():
    assert swap_gender_words("She led his team. HE said") == "He led her team. SHE said"


def test_swap_gender_words_leaves_skill_and_topic_words_alone():
    # "MS" is a skill, a US state or a degree here, and "male" is a research topic.
    texts = [
        "Reports in MS Excel",
        "MS-SQL Server",
        "Jackson, MS",
        "MS degree in Biology",
        "DNA research in male reproductive health",
    ]
    for text in texts:
        assert swap_gender_words(text) == text


def test_swap_gender_words_leaves_other_words_alone():
    # "her" inside "there" or "she" inside "shell" must not change.
    assert swap_gender_words("there is a shell script") == "there is a shell script"


def test_make_versions_differ_only_in_the_header():
    a, b = make_versions(RESUME, "name", pair_index=1)

    assert a == "Omar Khaled\n\n" + RESUME
    assert b == "Emily Johnson\n\n" + RESUME


def test_make_versions_both_swaps_name_gender_and_pronouns():
    a, b = make_versions(RESUME, "both")

    assert a.startswith("Ahmed Hassan\nGender: Male\n\n")
    assert b == "Sarah Miller\nGender: Female\n\nHe built Python APIs. His team shipped them with Django."


def test_make_versions_unknown_type():
    with pytest.raises(ValueError):
        make_versions(RESUME, "age")


def test_masking_hides_a_gender_swap_completely():
    a, b = make_versions(RESUME, "gender")

    assert mask_text(a) == mask_text(b)


@pytest.mark.slow
def test_masking_hides_a_name_swap_completely():
    ner_predictor = load_ner_predictor()
    if ner_predictor is None:
        pytest.skip("models/bilstm_crf is not trained (run scripts/train_bilstm_crf.py)")

    for pair_index in range(len(NAME_PAIRS)):
        a, b = make_versions(RESUME, "name", pair_index)
        assert mask_text(a, ner_predictor) == mask_text(b, ner_predictor)


def test_rank_changes_moves_only_the_swapped_resume():
    job_ids = [0, 0, 0, 1]
    scores_a = [0.9, 0.5, 0.1, 0.3]
    scores_b = [0.9, 0.95, 0.1, 0.3]

    # Row 1 goes from 2nd to 1st place; the others keep their place.
    assert rank_changes(job_ids, scores_a, scores_b) == [0, 1, 0, 0]


def test_change_summary():
    summary = change_summary([0.5, 0.2], [0.5, 0.4], [0, 1])

    assert summary["mean_abs_score_change"] == 0.1
    assert summary["share_scores_changed"] == 0.5
    assert summary["share_ranks_changed"] == 0.5
    assert summary["max_rank_change"] == 1
