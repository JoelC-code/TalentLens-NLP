import json

from app.rag.analyzer import analyze_with_gemini
from app.rag.chunker import CVChunk
from app.rag.requirements import JobRequirement
from app.rag.retriever import RequirementRetrieval, RetrievedChunk


def test_analyzer_discards_unknown_evidence_ids(monkeypatch):
    response = {
        "overall_summary": "The candidate documents relevant API experience.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": "fulfilled",
                "explanation": "The CV states that REST APIs were developed.",
                "evidence_chunk_ids": ["chunk-1", "not-a-real-chunk"],
            }
        ],
        "strengths": ["API development"],
        "gaps": [],
        "interview_questions": [
            {
                "category": "Technical Skills",
                "question": "How did you design the REST API?",
                "based_on": "REST API development experience",
                "requirement_id": "REQ-001",
                "evidence_chunk_ids": ["chunk-1", "fake-id"],
            }
        ],
    }
    monkeypatch.setattr(
        "app.rag.analyzer.ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )

    requirement = JobRequirement("REQ-001", "Experience developing REST APIs")
    chunk = CVChunk(
        "chunk-1", "candidate-1", "cv.pdf", "experience",
        "Developed REST APIs using Python"
    )
    retrieval = RequirementRetrieval(
        requirement,
        [RetrievedChunk(chunk, 0.91)],
    )

    analysis, questions = analyze_with_gemini(
        "prompt", [requirement], [retrieval]
    )
    assert analysis["requirements"][0]["status"] == "fulfilled"
    assert [item["chunk_id"] for item in analysis["requirements"][0]["evidence"]] == ["chunk-1"]
    assert questions[0]["evidence_chunk_ids"] == ["chunk-1"]


def test_analyzer_downgrades_unreferenced_fulfilled_decision(monkeypatch):
    response = {
        "overall_summary": "No traceable evidence was cited.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": "fulfilled",
                "explanation": "The model claims it is fulfilled.",
                "evidence_chunk_ids": ["unknown"],
            }
        ],
        "strengths": [],
        "gaps": [],
        "interview_questions": [],
    }
    monkeypatch.setattr(
        "app.rag.analyzer.ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )
    requirement = JobRequirement("REQ-001", "Experience developing REST APIs")
    retrieval = RequirementRetrieval(requirement, [])

    analysis, _ = analyze_with_gemini("prompt", [requirement], [retrieval])
    assert analysis["requirements"][0]["status"] == "not_found"
