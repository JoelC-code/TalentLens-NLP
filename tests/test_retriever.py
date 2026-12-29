import numpy as np

from app.rag.chunker import CVChunk
from app.rag.requirements import JobRequirement
from app.rag.retriever import rank_chunks_for_query, retrieve_requirements


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            value = text.casefold()
            if "rest" in value or "api" in value:
                vectors.append([1.0, 0.0])
            elif "sql" in value or "mysql" in value:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        values = np.asarray(vectors, dtype=float)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)


def sample_chunks():
    return [
        CVChunk("c1", "cand-1", "cv.pdf", "experience", "Developed REST APIs using Python"),
        CVChunk("c2", "cand-1", "cv.pdf", "experience", "Managed MySQL databases"),
        CVChunk("c3", "cand-1", "cv.pdf", "skills", "Communication and teamwork"),
    ]


def test_retriever_ranks_relevant_chunk_first():
    results = rank_chunks_for_query(
        "Experience developing REST APIs",
        sample_chunks(),
        model=FakeEmbeddingModel(),
        top_k=2,
        min_similarity=-1.0,
    )
    assert results[0].chunk.chunk_id == "c1"


def test_retrieve_requirements_returns_one_result_per_requirement():
    requirements = [
        JobRequirement("REQ-001", "Experience developing REST APIs"),
        JobRequirement("REQ-002", "Knowledge of SQL databases"),
    ]
    results = retrieve_requirements(
        requirements,
        sample_chunks(),
        model=FakeEmbeddingModel(),
        top_k=1,
        min_similarity=-1.0,
    )
    assert len(results) == 2
    assert results[0].matches[0].chunk.chunk_id == "c1"
    assert results[1].matches[0].chunk.chunk_id == "c2"
