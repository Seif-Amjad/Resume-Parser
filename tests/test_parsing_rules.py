"""Tests for the regex extractors and the skills dictionary.

Owner: Ahmed.
"""

from __future__ import annotations

import time

from resumind.parsing.api import parse_text
from resumind.parsing.rules import (
    extract_emails,
    extract_graduation_years,
    extract_links,
    extract_phones,
    extract_years_experience,
)
from resumind.parsing.skills import extract_skills
from resumind.schema import ParsedResume

RESUME = """Jane Doe
jane.doe@mail.com | +20 10 1234 5678 | github.com/janedoe

SUMMARY
Data scientist with 5+ years of experience building machine learning systems.

EDUCATION
B.Sc. Computer Science, Cairo University
2018 - 2022

EXPERIENCE
Senior Data Scientist, Acme
2022 - Present
Built models in Python, SQL and scikit-learn.

SKILLS
Python, pandas, TensorFlow, Docker, Kubernetes
"""


# ---------------------------------------------------------------------------
# Emails, phones and links
# ---------------------------------------------------------------------------


def test_extract_emails_returns_exact_spans():
    text = "Contact ali@mail.com or sara.hassan+cv@company.co.uk."
    emails = extract_emails(text)

    assert [email.text for email in emails] == ["ali@mail.com", "sara.hassan+cv@company.co.uk"]
    for email in emails:
        assert text[email.start : email.end] == email.text
        assert email.label == "EMAIL"
        assert email.source == "regex"
        assert email.confidence == 1.0


def test_extract_emails_is_fast_on_long_text_without_spaces():
    text = "a." * 50_000

    start = time.perf_counter()
    assert extract_emails(text) == []
    assert time.perf_counter() - start < 1


def test_extract_phones_support_international_and_egyptian_numbers():
    text = "Call +20 10 1234 5678, +1 (555) 123-4567 or 01012345678."
    phones = extract_phones(text)

    assert [phone.text for phone in phones] == [
        "+20 10 1234 5678",
        "+1 (555) 123-4567",
        "01012345678",
    ]
    for phone in phones:
        assert text[phone.start : phone.end] == phone.text


def test_extract_phones_ignore_date_ranges_and_plain_years():
    text = "2019 - 2024\n01/2020 - 03/2023\nGraduated in 2021.\n2020-2024"
    assert extract_phones(text) == []


def test_extract_phones_ignore_dotted_dates_and_unbalanced_parens():
    assert extract_phones("01.05.2020 - 01.06.2023") == []
    assert extract_phones("2018 - 2021 (10 years)") == []


def test_extract_links_strips_punctuation_deduplicates_and_ignores_email_domains():
    text = (
        "ali@mail.com, see https://github.com/ali/repo). "
        "Also www.ali.dev; linkedin.com/in/ali, https://github.com/ali/repo."
    )

    assert extract_links(text) == [
        "https://github.com/ali/repo",
        "www.ali.dev",
        "linkedin.com/in/ali",
    ]
    assert extract_links("write to jobs@linkedin.com") == []


# ---------------------------------------------------------------------------
# Graduation years and years of experience
# ---------------------------------------------------------------------------


def test_extract_graduation_years_from_education_and_degree_cues():
    text = (
        "Jane Doe\n"
        "EXPERIENCE\n"
        "Engineer, 2020 - 2024\n"
        "\n"
        "EDUCATION\n"
        "B.Sc. Computer Science, Cairo University\n"
        "2018 - 2022\n"
        "\n"
        "Expected graduation: 2026\n"
        "Class of 2019\n"
    )

    years, entities = extract_graduation_years(text)

    assert years == [2019, 2022, 2026]
    assert [entity.text for entity in entities] == ["2022", "2026", "2019"]
    for entity in entities:
        assert text[entity.start : entity.end] == entity.text
        assert entity.label == "GRADUATION_YEAR"


def test_extract_graduation_years_tracks_education_lines():
    text = (
        "SUMMARY\n"
        "B.Sc. Computer Science, Cairo University\n"
        "Data engineer with five years of experience.\n"
        "\n"
        "EDUCATION\n"
        "B.Sc. Computer Science, Cairo University\n"
        "2018 - 2022\n"
    )

    years, entities = extract_graduation_years(text)

    assert years == [2022]
    assert [entity.text for entity in entities] == ["2022"]
    assert text[entities[0].start : entities[0].end] == "2022"
    assert entities[0].start > text.index("EDUCATION")


def test_extract_graduation_years_keeps_only_the_end_of_a_range():
    for text in (
        "B.Sc. Computer Science (2018 - 2022)",
        "B.Sc. Computer Science (2018–2022)",
        "B.Sc. Computer Science (2018 to 2022)",
        "B.Sc. Computer Science (Sep 2018 - Jul 2022)",
        "B.Sc. Computer Science (09/2018 - 07/2022)",
    ):
        years, entities = extract_graduation_years(text)
        assert years == [2022]
        assert [(text[e.start : e.end], e.text) for e in entities] == [("2022", "2022")]

    assert extract_graduation_years("B.Sc. Computer Science (2023 - Present)")[0] == []


def test_extract_graduation_years_ignores_cue_lookalikes():
    assert extract_graduation_years("Exceeded expected revenue targets in 2022")[0] == []
    assert extract_graduation_years("Led MasterCard migration in 2021")[0] == []


def test_extract_graduation_years_dedupes_and_ignores_unrelated_dates():
    text = "Master of Science, graduated 2021\nGraduated 2021\n10 years old in 2020"

    assert extract_graduation_years(text)[0] == [2021]


def test_extract_graduation_years_ignores_sections_after_education():
    text = (
        "EDUCATION\n"
        "B.Sc. Computer Science, 2018 - 2022\n"
        "Awards: Hackathon 2020\n"
        "\n"
        "COURSES\n"
        "Machine Learning, 2024\n"
    )

    assert extract_graduation_years(text)[0] == [2022]


def test_extract_years_experience_reads_common_phrases():
    text = "I have 5+ years of experience. Before that, 3.5 yrs exp."

    value, entities = extract_years_experience(text)

    assert value == 5.0
    assert [entity.text for entity in entities] == ["5+ years of experience", "3.5 yrs exp"]
    for entity in entities:
        assert text[entity.start : entity.end] == entity.text
        assert entity.label == "YEARS_EXPERIENCE"


def test_extract_years_experience_reads_over_and_professional():
    assert extract_years_experience("over 4 years of professional experience")[0] == 4.0


def test_extract_years_experience_reads_possessive_years():
    assert extract_years_experience("3 years' experience")[0] == 3.0
    assert extract_years_experience("3 years’ work experience")[0] == 3.0


def test_extract_years_experience_ignores_ages():
    assert extract_years_experience("10 years old") == (None, [])


def test_extract_years_experience_sums_experience_ranges():
    value, entities = extract_years_experience(
        "EXPERIENCE\nEngineer, Acme, 2018 - 2022",
        current_year=2026,
    )

    assert value == 4.0
    assert entities == []


def test_extract_years_experience_merges_overlapping_ranges():
    text = "EXPERIENCE\nEngineer, 2018 - 2021\nSenior Engineer, 2020 - 2023"

    assert extract_years_experience(text, current_year=2026)[0] == 5.0


def test_extract_years_experience_sums_month_ranges():
    text = "EXPERIENCE\nEngineer, Jan 2020 - Jul 2022"

    assert extract_years_experience(text, current_year=2026)[0] == 2.5


def test_extract_years_experience_reads_numeric_and_short_dates():
    for dates in (
        "01/2020 - 07/2022",
        "1/2020 – 7/2022",
        "2020-01 to 2022-07",
        "Jan '20 - Jul '22",
        "Jan. 2020 - 07/2022",
    ):
        text = f"EXPERIENCE\nEngineer, {dates}"
        assert extract_years_experience(text, current_year=2026)[0] == 2.5

    text = "EXPERIENCE\nEngineer, 01/2024 - Present"
    assert extract_years_experience(text, current_year=2026, current_month=7)[0] == 2.5


def test_extract_years_experience_reads_present_month_range():
    text = "EXPERIENCE\nEngineer, Jan 2024 - Present"

    assert extract_years_experience(text, current_year=2026, current_month=7)[0] == 2.5


def test_extract_years_experience_uses_current_month_for_present():
    text = "EXPERIENCE\nEngineer, Aug 2026 - Present"

    assert extract_years_experience(text, current_year=2026, current_month=12)[0] == 0.3


def test_extract_years_experience_ignores_education_ranges():
    text = "EDUCATION\nB.Sc., 2018 - 2022"

    assert extract_years_experience(text, current_year=2026) == (None, [])


def test_extract_years_experience_ignores_sections_after_experience():
    text = (
        "EXPERIENCE\n"
        "Intern at Acme, Jul 2025 - Sep 2025\n"
        "\n"
        "CERTIFICATIONS\n"
        "CCNA, 2019 - 2022\n"
        "\n"
        "VOLUNTEERING\n"
        "IEEE member, 2020 - 2024\n"
    )

    assert extract_years_experience(text, current_year=2026)[0] == 0.2


def test_extract_years_experience_explicit_phrase_beats_ranges():
    text = "EXPERIENCE\nEngineer, 2018 - 2022\n6+ years of experience"

    value, entities = extract_years_experience(text, current_year=2026)

    assert value == 6.0
    assert [entity.text for entity in entities] == ["6+ years of experience"]


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


def test_extract_skills_is_case_insensitive():
    skills, entities = extract_skills("Python, SQL and Machine Learning")

    assert skills == ["machine learning", "python", "sql"]
    assert [entity.text for entity in entities] == ["Python", "SQL", "Machine Learning"]


def test_extract_skills_normalises_aliases():
    skills, entities = extract_skills("sklearn, k8s and golang")

    assert skills == ["go", "kubernetes", "scikit-learn"]
    assert [entity.text for entity in entities] == ["sklearn", "k8s", "golang"]


def test_extract_skills_matches_punctuation_heavy_names():
    skills, entities = extract_skills("C++, C#, .NET and Node.js.")

    assert skills == [".net", "c#", "c++", "node.js"]
    assert [entity.text for entity in entities] == ["C++", "C#", ".NET", "Node.js"]


def test_extract_skills_matches_dotted_and_slashed_names():
    skills, entities = extract_skills("React.js and PL/SQL")

    assert skills == ["pl/sql", "react"]
    assert [entity.text for entity in entities] == ["React.js", "PL/SQL"]


def test_extract_skills_short_aliases_need_uppercase():
    assert extract_skills("dl, tf, ar, ap")[0] == []
    assert extract_skills("TF")[0] == ["tensorflow"]
    assert extract_skills("DL")[0] == []


def test_extract_skills_ignores_short_skills_inside_compounds():
    text = (
        "C-level executive in the C-suite working 9 AM - 5 PM with valid DL "
        "and CD-ROM experience, R&D team"
    )

    assert extract_skills(text)[0] == []


def test_extract_skills_allows_slash_separated_short_skills():
    skills, entities = extract_skills("AI/ML, UI/UX, and C/C++")

    assert skills == ["artificial intelligence", "c", "c++", "machine learning", "ui", "ux"]
    assert [entity.text for entity in entities] == ["AI", "ML", "UI", "UX", "C", "C++"]


def test_extract_skills_matches_short_skills_in_prose():
    skills, entities = extract_skills("Experienced in C, R, and CI/CD")

    assert skills == ["c", "ci/cd", "r"]
    assert [entity.text for entity in entities] == ["C", "R", "CI/CD"]


def test_extract_skills_prefers_the_longest_span():
    skills, entities = extract_skills("JavaScript")

    assert skills == ["javascript"]
    assert [entity.text for entity in entities] == ["JavaScript"]


def test_extract_skills_ignores_short_skills_in_normal_words():
    assert extract_skills("ready to go, 5 pm, good architecture")[0] == []


def test_extract_skills_matches_short_skills_only_in_exact_case():
    assert extract_skills("Go and R")[0] == ["go", "r"]
    assert extract_skills("go and r")[0] == []


def test_extract_skills_matches_names_wrapped_over_two_lines():
    text = "Built machine\nlearning models and Power\nBI reports"
    skills, entities = extract_skills(text)

    assert skills == ["machine learning", "power bi"]
    for entity in entities:
        assert text[entity.start : entity.end] == entity.text

    assert extract_skills("Machine\n\nLearning")[0] == []


def test_extract_skills_ignores_skill_names_used_as_normal_words():
    for text in (
        "I excel at teamwork",
        "Worked at American Express",
        "express my ideas",
        "SWIFT transfers",
        "Go to market strategy",
        "Grade C",
        "Graduated in Spring 2024",
    ):
        assert extract_skills(text)[0] == []


def test_extract_skills_keeps_excel_at_the_end_of_a_line():
    assert extract_skills("Word, Excel\nIn 2020 I joined Acme")[0] == ["excel"]
    assert extract_skills("SQL and Excel\nAt Acme I built reports")[0] == ["excel", "sql"]
    assert extract_skills("People say I excel\nat teamwork")[0] == []


def test_extract_skills_matches_ambiguous_names_in_lists():
    assert extract_skills("Java, Spring, Hibernate")[0] == ["java", "spring"]
    assert extract_skills("node.js, express and excel")[0] == ["excel", "express", "node.js"]
    assert extract_skills("Built apps in Swift with Spark")[0] == ["apache spark", "swift"]


def test_extract_skills_matches_embedded_and_parallel_tools():
    skills, _ = extract_skills("Arduino, Verilog, ROS2, OpenMP, MPI and REST APIs")

    assert skills == ["arduino", "mpi", "openmp", "rest api", "ros", "verilog"]


def test_extract_skills_ignores_excluded_spans():
    assert extract_skills("python@mail.com", [(0, 15)]) == ([], [])
    assert extract_skills("github.com/java-repo", [(0, 20)]) == ([], [])


def test_parse_text_does_not_take_skills_from_contacts():
    parsed = parse_text("Ali\npython.dev@mail.com\ngithub.com/java-dev")
    assert parsed.skills == []


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


def test_parse_text_populates_rule_and_skill_fields():
    parsed = parse_text(RESUME)

    assert parsed.email == "jane.doe@mail.com"
    assert parsed.phone == "+20 10 1234 5678"
    assert parsed.links == ["github.com/janedoe"]
    assert parsed.skills == [
        "docker",
        "kubernetes",
        "machine learning",
        "pandas",
        "python",
        "scikit-learn",
        "sql",
        "tensorflow",
    ]
    assert parsed.graduation_years == [2022]
    assert parsed.years_experience == 5.0


def test_parse_text_entities_slice_raw_text_and_round_trip():
    parsed = parse_text(RESUME)

    assert parsed.is_stub is True
    assert parsed.entities
    for entity in parsed.entities:
        assert parsed.raw_text[entity.start : entity.end] == entity.text
        assert entity.label in {"EMAIL", "PHONE", "GRADUATION_YEAR", "YEARS_EXPERIENCE", "SKILL"}
        assert entity.source in {"regex", "dictionary"}
    assert [(e.start, e.end, e.label) for e in parsed.entities] == sorted(
        (e.start, e.end, e.label) for e in parsed.entities
    )
    assert ParsedResume.from_dict(parsed.to_dict()) == parsed
