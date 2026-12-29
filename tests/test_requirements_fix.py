from app.rag.requirements import parse_job_requirements


def test_parse_multiple_bullets_and_numbered_requirements():
    text = """Requirements:
    - Proficient in Python programming.
    - Experience developing REST APIs.
    3. Knowledge of SQL databases.
    - Familiarity with Git version control.
    """
    requirements = parse_job_requirements(text)
    assert len(requirements) == 4
    assert requirements[0].requirement_id == "REQ-001"
    assert requirements[1].text == "Experience developing REST APIs."
    assert requirements[-1].requirement_id == "REQ-004"


def test_bare_job_title_is_not_mistaken_for_a_requirement():
    assert parse_job_requirements("Web Developer,") == []
    assert parse_job_requirements("IT Intern") == []


def test_parse_inline_bullets_after_heading():
    requirements = parse_job_requirements(
        "Requirements: - Proficient in Python programming "
        "- Experience developing REST APIs - Knowledge of SQL databases"
    )
    assert len(requirements) == 3
    assert requirements[0].text.startswith("Proficient in Python")
    assert requirements[1].text.startswith("Experience developing REST APIs")


def test_parse_labelled_comma_separated_skills():
    requirements = parse_job_requirements("Technical Skills: Python, SQL, Git")
    assert [item.text for item in requirements] == ["Python", "SQL", "Git"]


def test_parse_single_paragraph_sentences():
    requirements = parse_job_requirements(
        "Proficient in Python programming. Experience developing REST APIs. "
        "Knowledge of SQL databases."
    )
    assert len(requirements) == 3


def test_empty_job_description_returns_empty_list():
    assert parse_job_requirements("  ") == []
