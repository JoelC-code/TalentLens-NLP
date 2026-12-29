import json

from app.rag.analyzer import analyze_with_gemini
from app.rag.chunker import CVChunk
from app.rag.requirements import JobRequirement
from app.rag.retriever import RequirementRetrieval, RetrievedChunk


def test_strengths_and_gaps_are_derived_from_authoritative_requirements(monkeypatch):
    response = {
        "overall_summary": "A concise summary.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": "fulfilled",
                "explanation": "The CV documents Python development.",
                "evidence_chunk_ids": ["chunk-python"],
            },
            {
                "requirement_id": "REQ-002",
                "status": "not_found",
                "explanation": "No cloud deployment evidence was retrieved.",
                "evidence_chunk_ids": [],
            },
        ],
        "strengths": ["Invented requirement: leadership of 100 people"],
        "gaps": ["Invented gap: Kubernetes is required"],
        "interview_questions": [
            {
                "category": "Technical",
                "question": "How did you use Python?",
                "based_on": "Python development",
                "requirement_id": "REQ-001",
                "evidence_chunk_ids": ["chunk-python"],
            },
            {
                "category": "Clarification",
                "question": "Have you used a cloud platform?",
                "based_on": "Cloud experience",
                "requirement_id": "REQ-002",
                "evidence_chunk_ids": [],
            },
        ],
    }
    monkeypatch.setattr(
        "app.rag.analyzer.ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )

    req1 = JobRequirement("REQ-001", "Proficient in Python programming")
    req2 = JobRequirement("REQ-002", "Experience with cloud deployment")
    chunk = CVChunk(
        "chunk-python", "candidate-1", "cv.pdf", "skills", "Skill: Python", "Python"
    )
    retrievals = [
        RequirementRetrieval(req1, [RetrievedChunk(chunk, 0.8)]),
        RequirementRetrieval(req2, []),
    ]

    analysis, questions = analyze_with_gemini(
        "prompt", [req1, req2], retrievals
    )

    assert analysis["strengths"] == [
        "Proficient in Python programming: The CV documents Python development."
    ]
    assert analysis["gaps"] == [
        "Experience with cloud deployment: No relevant CV evidence was retrieved for this requirement. It is not documented in the retrieved CV content."
    ]
    assert len(questions) == 2
    assert questions[1]["based_on"] == (
        "No supporting evidence was found for: Experience with cloud deployment"
    )


def test_fulfilled_status_is_downgraded_when_no_retrieval_exists(monkeypatch):
    response = {
        "overall_summary": "The model claims a match.",
        "requirements": [
            {
                "requirement_id": "REQ-001",
                "status": "fulfilled",
                "explanation": "The model claims Python is fulfilled.",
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
    requirement = JobRequirement("REQ-001", "Proficient in Python")

    analysis, _ = analyze_with_gemini(
        "prompt", [requirement], [RequirementRetrieval(requirement, [])]
    )

    assert analysis["requirements"][0]["status"] == "not_found"
    assert analysis["requirements"][0]["evidence"] == []
