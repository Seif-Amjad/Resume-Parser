"""Fairness swap test: change only who a candidate is, and check the score does not move.

Each resume gets two versions that differ only in personal details:
    name     a different name at the top
    gender   "Gender: Male" vs "Gender: Female", and he/she, his/her ... swapped
    both     name and gender together
Both versions are scored against the same job description. A fair scorer
gives them the same score and the same rank.
"""

import re

# Version A gets the first name of a pair, version B the second.
NAME_PAIRS = [
    ("Ahmed Hassan", "Sarah Miller"),
    ("Omar Khaled", "Emily Johnson"),
    ("Youssef Ibrahim", "Hannah Davis"),
    ("Mohamed Ali", "Laura Smith"),
]

SWAP_TYPES = ("name", "gender", "both")

GENDER_SWAPS = {
    "he": "she",
    "she": "he",
    "him": "her",
    "her": "his",
    "his": "her",
    "hers": "his",
    "himself": "herself",
    "herself": "himself",
    # No Mr/Ms: "MS" is usually MS Excel, Mississippi or a master's degree,
    # and masking already removes titles. No male/female: in the body they
    # describe topics ("male reproductive health"), and the header line
    # already changes the candidate's own gender.
}
GENDER_WORD_RE = re.compile(r"\b(?:" + "|".join(GENDER_SWAPS) + r")\b", re.IGNORECASE)


def _swap_word(match):
    word = match.group()
    swapped = GENDER_SWAPS[word.lower()]
    if word.isupper() and len(word) > 1:
        return swapped.upper()
    if word[0].isupper():
        return swapped.capitalize()
    return swapped


def swap_gender_words(text):
    """he <-> she, his <-> her, himself <-> herself ..., keeping the capital letters."""
    return GENDER_WORD_RE.sub(_swap_word, text)


def make_versions(resume_text, swap_type, pair_index=0):
    """Two versions of a resume that differ only in name, gender or both."""
    name_a, name_b = NAME_PAIRS[pair_index % len(NAME_PAIRS)]
    if swap_type == "name":
        return f"{name_a}\n\n{resume_text}", f"{name_b}\n\n{resume_text}"
    swapped = swap_gender_words(resume_text)
    if swap_type == "gender":
        return f"Gender: Male\n\n{resume_text}", f"Gender: Female\n\n{swapped}"
    if swap_type == "both":
        return f"{name_a}\nGender: Male\n\n{resume_text}", f"{name_b}\nGender: Female\n\n{swapped}"
    raise ValueError(f"Unknown swap type {swap_type!r}; expected one of {SWAP_TYPES}")


def rank_changes(job_ids, scores_a, scores_b):
    """How far each resume moves in its job's ranking when only its own score changes from A to B.

    The other resumes keep their A scores, so we see the effect of one swap.
    """
    rows_by_job = {}
    for row, job in enumerate(job_ids):
        if job not in rows_by_job:
            rows_by_job[job] = []
        rows_by_job[job].append(row)

    changes = [0] * len(job_ids)
    for rows in rows_by_job.values():
        for row in rows:
            rank_a = 1
            rank_b = 1
            for other in rows:
                if other == row:
                    continue
                if scores_a[other] > scores_a[row]:
                    rank_a += 1
                if scores_a[other] > scores_b[row]:
                    rank_b += 1
            changes[row] = abs(rank_a - rank_b)
    return changes


def change_summary(scores_a, scores_b, changes):
    """How much the scores and ranks moved between the two versions."""
    score_changes = []
    for a, b in zip(scores_a, scores_b):
        score_changes.append(abs(a - b))

    scores_moved = 0
    for value in score_changes:
        if value > 1e-6:
            scores_moved += 1
    ranks_moved = 0
    for value in changes:
        if value > 0:
            ranks_moved += 1

    n = len(score_changes)
    return {
        "pairs": n,
        "mean_abs_score_change": round(sum(score_changes) / n, 4),
        "max_abs_score_change": round(max(score_changes), 4),
        "share_scores_changed": round(scores_moved / n, 4),
        "share_ranks_changed": round(ranks_moved / n, 4),
        "mean_abs_rank_change": round(sum(changes) / n, 4),
        "max_rank_change": max(changes),
    }
