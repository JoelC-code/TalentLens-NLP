import json

from app.rag.analyzer import analyze_with_gemini
from app.rag.chunker import CVChunk
from app.rag.requirements import JobRequirement
from app.rag.retriever import RequirementRetrieval, RetrievedChunk


def _run_single_requirement(monkeypatch, requirement_text, chunk_text, status="fulfilled"):
    response = {
        "overall_summary": "The candidate is a strong match.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": status,
                "explanation": "The model says this requirement is supported.",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
        "strengths": ["Unverified strength"],
        "gaps": [],
        "interview_questions": [],
    }
    monkeypatch.setattr(
        "app.rag.analyzer.ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )
    requirement = JobRequirement("REQ-001", requirement_text)
    chunk = CVChunk(
        "chunk-1", "candidate-1", "cv.pdf", "experience", chunk_text
    )
    retrieval = RequirementRetrieval(requirement, [RetrievedChunk(chunk, 0.88)])
    analysis, questions = analyze_with_gemini("prompt", [requirement], [retrieval])
    return analysis["requirements"][0], analysis, questions


def test_analyzer_downgrades_sql_claim_based_only_on_spreadsheets(monkeypatch):
    item, analysis, _ = _run_single_requirement(
        monkeypatch,
        "Knowledge of SQL databases",
        "Managed inventory data using Google Sheets and Microsoft Excel",
    )
    assert item["status"] == "not_found"
    assert item["evidence"] == []
    assert "not explicitly document SQL" in item["explanation"]
    assert "1 not documented" in analysis["overall_summary"]


def test_analyzer_downgrades_backend_fulfilled_to_partial_for_website_only(monkeypatch):
    item, _, _ = _run_single_requirement(
        monkeypatch,
        "Assist in developing backend applications",
        "Designed and built a website for inventory management",
    )
    assert item["status"] == "partially_fulfilled"
    assert item["evidence"][0]["chunk_id"] == "chunk-1"
    assert "does not specify backend" in item["explanation"]


def test_analyzer_does_not_count_equipment_operation_as_troubleshooting(monkeypatch):
    item, _, _ = _run_single_requirement(
        monkeypatch,
        "Ability to troubleshoot technical issues",
        "Operated OBS Studio, DroidCam, cameras and audio mixer",
    )
    assert item["status"] == "not_found"
    assert item["evidence"] == []


def test_analyzer_keeps_direct_web_development_evidence(monkeypatch):
    item, _, _ = _run_single_requirement(
        monkeypatch,
        "Understanding of web development",
        "Designed and built a website for inventory management",
    )
    assert item["status"] == "fulfilled"
    assert item["evidence"][0]["chunk_id"] == "chunk-1"


def test_analyzer_keeps_spreadsheet_data_handling_as_partial_database_evidence(monkeypatch):
    item, _, _ = _run_single_requirement(
        monkeypatch,
        "Support database management",
        "Mengelola data inventaris menggunakan Google Sheets dan Microsoft Excel",
    )
    assert item["status"] == "partially_fulfilled"
    assert "does not identify a database system" in item["explanation"]


def test_analyzer_does_not_accept_general_coordination_as_development_team_experience(monkeypatch):
    item, _, _ = _run_single_requirement(
        monkeypatch,
        "Collaborate with the development team",
        "Coordinated with vendors and committee members",
    )
    assert item["status"] == "not_found"
    assert item["evidence"] == []


def test_questions_do_not_keep_unrelated_chunk_ids_after_evidence_is_rejected(monkeypatch):
    response = {
        "overall_summary": "The candidate is a strong match.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": "fulfilled",
                "explanation": "Spreadsheet work proves SQL.",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
        "strengths": [],
        "gaps": [],
        "interview_questions": [
            {
                "category": "Technical",
                "question": "Which SQL databases have you used?",
                "based_on": "A spreadsheet record.",
                "requirement_id": "REQ-001",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
    }
    monkeypatch.setattr(
        "app.rag.analyzer.ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )
    requirement = JobRequirement("REQ-001", "Knowledge of SQL databases")
    chunk = CVChunk(
        "chunk-1", "candidate-1", "cv.pdf", "experience",
        "Managed inventory data using Google Sheets and Excel",
    )
    retrieval = RequirementRetrieval(requirement, [RetrievedChunk(chunk, 0.88)])

    analysis, questions = analyze_with_gemini("prompt", [requirement], [retrieval])

    assert analysis["requirements"][0]["status"] == "not_found"
    assert len(questions) == 1
    assert questions[0]["evidence_chunk_ids"] == []
    assert questions[0]["based_on"] == "No supporting evidence was found for: Knowledge of SQL databases"
