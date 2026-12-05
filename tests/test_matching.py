"""Tests for skill and experience matching."""

from resumind.parsing.api import parse_text
from resumind.ranking.matching import experience_match, job_skills, required_years, skill_match


def test_job_skills_uses_canonical_names():
    assert job_skills("We need Python, SQL and Docker on AWS.") == ["aws", "docker", "python", "sql"]
    # Aliases map to the same names the resume parser uses.
    assert job_skills("Strong JS and ML background") == ["javascript", "machine learning"]


def test_skill_match_splits_matched_and_missing():
    result = skill_match(["docker", "python", "sql"], ["excel", "python", "sql"])

    assert result["matched"] == ["python", "sql"]
    assert result["missing"] == ["docker"]
    assert result["score"] == 0.6667


def test_skill_match_is_unknown_when_job_lists_no_skills():
    result = skill_match([], ["python"])

    assert result == {"matched": [], "missing": [], "score": None}


def test_skill_match_with_a_parsed_resume():
    resume = parse_text("Skills: Python, SQL, Excel")

    result = skill_match(job_skills("Python developer who knows Docker"), resume.skills)

    assert result["matched"] == ["python"]
    assert result["missing"] == ["docker"]
    assert result["score"] == 0.5


def test_required_years_single_phrase():
    assert required_years("At least 3+ years of experience with Python.") == 3.0
    assert required_years("Minimum 4 years professional experience") == 4.0


def test_required_years_range_takes_lower_number():
    assert required_years("3-5 years of experience in sales") == 3.0
    assert required_years("2 to 4 yrs relevant experience") == 2.0


def test_required_years_takes_the_largest_requirement():
    text = "5+ years of experience in software, 2 years of experience with AWS"

    assert required_years(text) == 5.0


def test_required_years_none_when_not_asked():
    assert required_years("Great team, founded 2010-2020, no experience needed.") is None


def test_experience_match():
    assert experience_match(None, 3.0) is None
    assert experience_match(4.0, 2.0) == 0.5
    assert experience_match(4.0, 6.0) == 1.0
    # The parser found no years in the resume, so the score is unknown.
    assert experience_match(4.0, None) is None
