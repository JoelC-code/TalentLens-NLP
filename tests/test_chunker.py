from app.extraction.schema import CVData
from app.rag.chunker import build_classifier_chunks, build_cv_chunks


def sample_cv():
    return CVData.model_validate(
        {
            "source_file": "candidate.pdf",
            "personal_info": {"headline": "Backend Developer"},
            "skills": ["Python", "SQL"],
            "experience": [
                {
                    "title": "Backend Intern",
                    "company": "Example Co",
                    "responsibilities": [
                        "Developed REST APIs using Python",
                        "Managed MySQL databases",
                    ],
                    "evidence": "Developed REST APIs using Python",
                }
            ],
            "education": [
                {
                    "institution": "Example University",
                    "degree": "Bachelor",
                    "field_of_study": "Information Systems",
                }
            ],
            "projects": [{"name": "Portfolio API", "description": "Built a REST API"}],
        }
    )


def test_rag_chunks_have_section_metadata_and_candidate_id():
    chunks = build_cv_chunks(
        sample_cv(),
        candidate_id="candidate-123",
        raw_text="Developed REST APIs using Python",
        granular=True,
    )
    assert chunks
    assert all(chunk.candidate_id == "candidate-123" for chunk in chunks)
    assert any(chunk.section == "skills" for chunk in chunks)
    assert any(chunk.section == "experience" for chunk in chunks)
    assert any(chunk.source_quote == "Developed REST APIs using Python" for chunk in chunks)


def test_classifier_wrapper_keeps_broad_chunking():
    chunks = build_classifier_chunks(sample_cv())
    assert any("Python, SQL" in chunk for chunk in chunks)
    assert any("Developed REST APIs using Python" in chunk for chunk in chunks)
