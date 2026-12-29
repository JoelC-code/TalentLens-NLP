from app.rag.requirements import parse_job_requirements


def test_parse_bulleted_job_description():
    requirements = parse_job_requirements(
        "Requirements:\n"
        "- Proficient in Python programming.\n"
        "- Experience developing REST APIs.\n"
        "- Knowledge of SQL databases."
    )
    assert len(requirements) == 3
    assert requirements[0].requirement_id == "REQ-001"
    assert requirements[1].text == "Experience developing REST APIs."


def test_empty_job_description_returns_empty_list():
    assert parse_job_requirements("  ") == []


def test_single_paragraph_is_split_into_sentences():
    requirements = parse_job_requirements(
        "Proficient in Python programming. Experience developing REST APIs."
    )
    assert len(requirements) == 2
