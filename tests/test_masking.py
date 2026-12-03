"""Tests for bias masking (resumind/masking.py)."""

import resumind
from resumind.masking import mask_entities, mask_patterns, mask_resume, neutralise_pronouns
from resumind.schema import Entity, ParsedResume


def make_resume(text, name=None, email=None, phone=None, location=None, links=None, entities=None):
    """Build a ParsedResume by hand, as the real parser would fill it."""
    return ParsedResume(
        resume_id="test",
        raw_text=text,
        name=name,
        email=email,
        phone=phone,
        location=location,
        links=links or [],
        entities=entities or [],
    )


# --- contact details -----------------------------------------------------------


def test_masks_email():
    assert mask_patterns("Contact: jane.doe@mail.com") == "Contact: [EMAIL]"


def test_masks_urls():
    text = "https://github.com/janedoe and linkedin.com/in/jane-doe"
    assert mask_patterns(text) == "[URL] and [URL]"


def test_masks_phone_numbers():
    assert mask_patterns("Phone: +20 100 123 4567") == "Phone: [PHONE]"
    assert mask_patterns("Call (555) 123-4567") == "Call [PHONE]"
    assert mask_patterns("Mobile 01012345678") == "Mobile [PHONE]"


def test_keeps_year_ranges():
    """Year ranges look a bit like phones but have only 8 digits."""
    text = "Data Analyst, 2018 - 2021"
    assert mask_patterns(text) == text


# --- personal "Label: value" fields --------------------------------------------


def test_masks_personal_fields_and_keeps_labels():
    text = (
        "Gender: Female\n"
        "Date of Birth: 01/02/1999\n"
        "Marital Status: Married\n"
        "Military Status: Exempted\n"
        "Nationality: Egyptian\n"
        "Religion: Muslim\n"
        "Address: 12 Tahrir St, Cairo"
    )
    expected = (
        "Gender: [GENDER]\n"
        "Date of Birth: [AGE]\n"
        "Marital Status: [MARITAL_STATUS]\n"
        "Military Status: [MILITARY_STATUS]\n"
        "Nationality: [NATIONALITY]\n"
        "Religion: [RELIGION]\n"
        "Address: [LOCATION]"
    )
    assert mask_patterns(text) == expected


def test_masks_several_fields_on_one_line():
    masked = mask_patterns("Age: 25 | Nationality: Egyptian")
    assert "25" not in masked
    assert "Egyptian" not in masked
    assert "[AGE]" in masked
    assert "[NATIONALITY]" in masked


def test_masks_years_old_but_not_years_of_experience():
    assert mask_patterns("I am 25 years old") == "I am [AGE]"
    text = "5 years of experience in Python"
    assert mask_patterns(text) == text


def test_keeps_graduation_years():
    text = "B.Sc. Computer Science, Cairo University, 2021"
    assert mask_patterns(text) == text


def test_removes_titles_but_not_the_verb_miss():
    assert mask_patterns("Mrs. Smith and Mr Jones") == "Smith and Jones"
    text = "I never miss a deadline"
    assert mask_patterns(text) == text


# --- pronouns ------------------------------------------------------------------


def test_neutralises_pronouns_and_keeps_capitals():
    text = "She led the team. Her work helped him and his manager."
    expected = "They led the team. Their work helped them and their manager."
    assert neutralise_pronouns(text) == expected


def test_pronouns_only_match_whole_words():
    text = "Shell scripting, the theme, other tasks"
    assert neutralise_pronouns(text) == text


# --- names and entities --------------------------------------------------------


def test_masks_full_name_and_first_name_alone():
    resume = make_resume("Ali Hassan\nAli built the API.", name="Ali Hassan")
    assert mask_resume(resume) == "[NAME]\n[NAME] built the API."


def test_name_masking_is_whole_word_and_ignores_case():
    resume = make_resume("ALI HASSAN worked with Alice on quality checks.", name="Ali Hassan")
    assert mask_resume(resume) == "[NAME] worked with Alice on quality checks."


def test_masks_location_and_links_from_parser():
    resume = make_resume(
        "Based in Nasr City. Portfolio: janedoe.dev",
        location="Nasr City",
        links=["janedoe.dev"],
    )
    assert mask_resume(resume) == "Based in [LOCATION]. Portfolio: [URL]"


def test_masks_entities_by_offsets():
    text = "Jane Doe works in Cairo"
    entities = [
        Entity(text="Jane Doe", label="NAME", start=0, end=8),
        Entity(text="Cairo", label="LOCATION", start=18, end=23),
        Entity(text="works", label="DESIGNATION", start=9, end=14),  # not personal, kept
    ]
    assert mask_entities(text, entities) == "[NAME] works in [LOCATION]"


def test_overlapping_entities_are_masked_once():
    text = "Email jane@mail.com now"
    entities = [
        Entity(text="jane@mail.com", label="EMAIL", start=6, end=19, source="regex"),
        Entity(text="jane@mail.com", label="EMAIL", start=6, end=19, source="ner"),
    ]
    assert mask_entities(text, entities) == "Email [EMAIL] now"


def test_text_without_personal_details_is_unchanged():
    text = "Skills: Python, SQL, machine learning. 3 years of experience in data analysis (2018 - 2021)."
    assert mask_resume(make_resume(text)) == text


# --- swap test: only name and gender differ ------------------------------------


def make_swap_pair():
    ahmed = make_resume(
        "Mr. Ahmed Hassan\nahmed.h@mail.com\nGender: Male\nMilitary Status: Completed\n"
        "He built ML models in Python. His team used SQL.",
        name="Ahmed Hassan",
        email="ahmed.h@mail.com",
    )
    sara = make_resume(
        "Ms. Sara Ali\nsara.ali@mail.com\nGender: Female\nMilitary Status: Exempted\n"
        "She built ML models in Python. Her team used SQL.",
        name="Sara Ali",
        email="sara.ali@mail.com",
    )
    return ahmed, sara


def test_swapped_resumes_mask_to_the_same_text():
    ahmed, sara = make_swap_pair()
    assert mask_resume(ahmed) == mask_resume(sara)


def test_swapped_resumes_get_the_same_score():
    ahmed, sara = make_swap_pair()
    job = "Machine learning engineer with Python and SQL"
    result = resumind.screen(job, [ahmed, sara])
    assert result.candidates[0].score == result.candidates[1].score
