from app.rag.requirements import parse_job_requirements


def _real_it_intern_description():
    return """Job Position: IT Intern

Requirements:
- Basic knowledge of Python programming.
- Understanding of REST API development.
- Knowledge of SQL databases.
- Familiarity with Git version control.
- Understanding of web development.
- Ability to troubleshoot technical issues.

Responsibilities:
- Assist in developing backend applications.
- Support database management.
- Collaborate with the development team."""


def test_real_it_intern_description_returns_exactly_nine_clean_items():
    requirements = parse_job_requirements(_real_it_intern_description())

    expected = [
        "Basic knowledge of Python programming.",
        "Understanding of REST API development.",
        "Knowledge of SQL databases.",
        "Familiarity with Git version control.",
        "Understanding of web development.",
        "Ability to troubleshoot technical issues.",
        "Assist in developing backend applications.",
        "Support database management.",
        "Collaborate with the development team.",
    ]

    assert [item.text for item in requirements] == expected
    assert [item.requirement_id for item in requirements] == [
        f"REQ-{index:03d}" for index in range(1, 10)
    ]


def test_flattened_job_description_does_not_include_headings_or_trailing_r():
    text = """Job Position: IT Intern  Requirements
- Basic knowledge of Python programming.
- Understanding of REST API development.
- Knowledge of SQL databases.
- Familiarity with Git version control.
- Understanding of web development.
- Ability to troubleshoot technical issues. Responsibilities
- Assist in developing backend applications.
- Support database management.
- Collaborate with the development team.r"""

    requirements = parse_job_requirements(text)
    assert len(requirements) == 9
    assert requirements[0].text == "Basic knowledge of Python programming."
    assert requirements[5].text == "Ability to troubleshoot technical issues."
    assert requirements[-1].text == "Collaborate with the development team."
    assert all("Requirements" not in item.text for item in requirements)
    assert all("Responsibilities" not in item.text for item in requirements)


def test_job_position_metadata_is_not_a_requirement():
    assert parse_job_requirements("Job Position: IT Intern") == []
