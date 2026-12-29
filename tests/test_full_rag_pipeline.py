import json

import numpy as np

from app.extraction.schema import CVData
from app.rag.rag_pipeline import run_rag_pipeline


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            value = text.casefold()
            if "rest" in value or "api" in value:
                vectors.append([1.0, 0.0])
            elif "python" in value:
                vectors.append([0.8, 0.2])
            else:
                vectors.append([0.2, 0.8])
        values = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)


def test_full_rag_pipeline_with_mocked_gemini(monkeypatch):
    cv = CVData.model_validate(
        {
            "source_file": "candidate.pdf",
            "skills": ["Python"],
            "experience": [
                {
                    "title": "Backend Developer",
                    "responsibilities": ["Developed REST APIs using Python"],
                    "evidence": "Developed REST APIs using Python",
                }
            ],
        }
    )

    def fake_gemini(prompt, schema=None):
        payload = {
            "overall_summary": "The CV documents REST API development experience.",
            "requirements": [
                {
                    "requirement_id": "REQ-001",
                    "status": "fulfilled",
                    "explanation": "The experience section describes REST API development.",
                    "evidence_chunk_ids": ["experience-001-responsibility-001"],
                }
            ],
            "strengths": ["REST API development"],
            "gaps": [],
            "interview_questions": [
                {
                    "category": "Technical Skills",
                    "question": "How did you design the REST APIs?",
                    "based_on": "The CV says the candidate developed REST APIs using Python.",
                    "requirement_id": "REQ-001",
                    "evidence_chunk_ids": ["experience-001-responsibility-001"],
                }
            ],
        }
        return json.dumps(payload)

    monkeypatch.setattr("app.rag.analyzer.ask_gemini", fake_gemini)

    result = run_rag_pipeline(
        cv=cv,
        job_description="Experience developing REST APIs",
        position="Backend Developer",
        candidate_id="application-001",
        raw_text="Developed REST APIs using Python",
        model=FakeEmbeddingModel(),
        persist=False,
        top_k=2,
    )

    assert result["status"] == "completed"
    assert result["candidate_id"] == "application-001"
    assert result["requirements"][0]["status"] == "fulfilled"
    assert result["requirements"][0]["evidence"][0]["chunk_id"] == "experience-001-responsibility-001"
    assert len(result["interview_questions"]) == 1
    assert result["indexed_chunks"]
