from app.rag.evidence_guard import validate_selected_evidence


def test_spreadsheet_is_not_accepted_as_sql_evidence():
    result = validate_selected_evidence(
        "Knowledge of SQL databases",
        [{"chunk_id": "sheets", "text": "Managed inventory data using Google Sheets and Excel", "section": "experience"}],
    )
    assert result["strict"] is True
    assert result["level"] == "none"
    assert result["evidence"] == []
    assert "SQL" in result["reason"]


def test_sql_tool_name_is_accepted_as_direct_evidence():
    result = validate_selected_evidence(
        "Knowledge of SQL databases",
        [{"chunk_id": "mysql", "text": "Used MySQL to manage relational tables", "section": "projects"}],
    )
    assert result["level"] == "full"
    assert [item["chunk_id"] for item in result["evidence"]] == ["mysql"]


def test_operating_equipment_is_not_automatically_troubleshooting():
    result = validate_selected_evidence(
        "Ability to troubleshoot technical issues",
        [{"chunk_id": "obs", "text": "Operated OBS Studio, cameras and audio mixer", "section": "experience"}],
    )
    assert result["level"] == "none"


def test_general_team_coordination_is_not_software_team_collaboration():
    result = validate_selected_evidence(
        "Collaborate with the development team",
        [{"chunk_id": "team", "text": "Coordinated with vendors and committee members", "section": "experience"}],
    )
    assert result["level"] == "none"


def test_website_project_is_only_partial_backend_evidence():
    result = validate_selected_evidence(
        "Assist in developing backend applications",
        [{"chunk_id": "website", "text": "Designed and built a website for inventory management", "section": "projects"}],
    )
    assert result["level"] == "partial"
    assert [item["chunk_id"] for item in result["evidence"]] == ["website"]


def test_website_project_supports_general_web_development():
    result = validate_selected_evidence(
        "Understanding of web development",
        [{"chunk_id": "website", "text": "Designed and built a website for inventory management", "section": "projects"}],
    )
    assert result["level"] == "full"


def test_indonesian_website_project_counts_as_partial_backend_evidence():
    result = validate_selected_evidence(
        "Assist in developing backend applications",
        [{"chunk_id": "website-id", "text": "Merancang dan membangun situs web manajemen inventaris", "section": "projects"}],
    )
    assert result["level"] == "partial"


def test_indonesian_web_development_is_recognized():
    result = validate_selected_evidence(
        "Understanding of web development",
        [{"chunk_id": "web-id", "text": "Pengembangan Web Dasar; merancang dan membangun situs web", "section": "skills"}],
    )
    assert result["level"] == "full"


def test_indonesian_spreadsheet_data_handling_is_only_partial_database_evidence():
    result = validate_selected_evidence(
        "Support database management",
        [{"chunk_id": "sheets-id", "text": "Mengelola data inventaris menggunakan Google Sheets", "section": "experience"}],
    )
    assert result["level"] == "partial"


def test_indonesian_technical_problem_solving_is_recognized():
    result = validate_selected_evidence(
        "Ability to troubleshoot technical issues",
        [{"chunk_id": "fix-id", "text": "Mengatasi masalah teknis pada perangkat audio", "section": "experience"}],
    )
    assert result["level"] == "full"
