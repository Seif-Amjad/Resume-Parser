"""Tests for finding a name below the first line (resumind/parsing/top_names.py)."""

import pytest

from resumind.masking import mask_resume
from resumind.parsing.top_names import find_with_top_names, looks_like_name
from resumind.schema import Entity, ParsedResume


def first_two_words_are_the_name(text):
    """Stands in for the LSTM: always takes the first two words for the name."""
    end = text.index(" ", text.index(" ") + 1) if text.count(" ") > 1 else len(text)
    end = min(end, text.index("\n"))
    return [Entity(text=text[:end], label="NAME", start=0, end=end)]


def found_names(text):
    entities = find_with_top_names(text, first_two_words_are_the_name)
    for entity in entities:
        assert text[entity.start:entity.end] == entity.text
    return [entity.text for entity in entities]


@pytest.mark.parametrize(
    "line", ["Sara Ali", "OMAR KHALED", "Omar bin Khaled", "Mary-Jane O'Neil", "José García"]
)
def test_lines_that_look_like_a_name(line):
    assert looks_like_name(line)


@pytest.mark.parametrize(
    "line",
    ["Curriculum Vitae", "Senior Data Analyst", "sara@mail.com", "+20 100 555 7788", "Resume",
     "Looking for a new role", "SkillsTableau Desktop", "I build web apps in Python and SQL"],
)
def test_lines_that_do_not_look_like_a_name(line):
    assert not looks_like_name(line)


@pytest.mark.parametrize(
    "top",
    ["", "Curriculum Vitae\n", "Data Analyst\n", "sara@mail.com | 01012345678\n", "Cairo, Egypt\n\n",
     "CURRICULUM VITAE\nData Analyst\n01012345678\n"],
)
def test_name_is_found_below_other_lines(top):
    assert "Sara Ali" in found_names(top + "Sara Ali\n\nBuilt reports in SQL.")


def test_heading_is_not_a_name_when_the_real_name_is_found():
    assert found_names("Data Analyst\nSara Ali\n\nBuilt reports in SQL.") == ["Sara Ali"]


def test_name_and_job_title_without_a_separator_stay_hidden():
    assert found_names("Sara Ali Accountant\n\nBuilt reports in SQL.") == ["Sara Ali"]


def test_whole_long_name_is_found():
    assert found_names("Resume\nFatma El Sayed\n\nBuilt reports.") == ["Fatma El Sayed"]


def test_job_title_after_the_name_is_kept():
    assert found_names("Sara Ali - Data Analyst\n\nBuilt reports.") == ["Sara Ali"]


def test_headline_under_the_name_is_hidden_on_its_own_line_only():
    text = "Sara Ali\nMachine Learning\n\nSara built Machine Learning models."
    entities = find_with_top_names(text, first_two_words_are_the_name)
    resume = ParsedResume(resume_id="1", raw_text=text, name="Sara Ali", entities=entities)

    assert mask_resume(resume) == "[NAME]\n[NAME]\n\n[NAME] built Machine Learning models."


def test_other_entities_are_kept():
    text = "Curriculum Vitae\nSara Ali\nPython"

    def find_skill(text):
        start = text.index("Python")
        return [Entity(text="Python", label="SKILL", start=start, end=start + 6)]

    assert [entity.text for entity in find_with_top_names(text, find_skill)] == ["Python"]
