"""Requirement-level semantic retrieval using Sentence Transformer embeddings."""

from dataclasses import dataclass
import os

import numpy as np

from app.rag.chunker import CVChunk
from app.rag.requirements import JobRequirement
from app.services.embedding_model import get_embedding_model


@dataclass
class RetrievedChunk:
    chunk: CVChunk
    similarity: float

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_dict(),
            "similarity": round(float(self.similarity), 4),
        }


@dataclass
class RequirementRetrieval:
    requirement: JobRequirement
    matches: list[RetrievedChunk]

    def to_dict(self) -> dict:
        return {
            "requirement_id": self.requirement.requirement_id,
            "requirement": self.requirement.text,
            "matches": [match.to_dict() for match in self.matches],
        }


def encode_texts(texts: list[str], model=None) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=float)
    active_model = model or get_embedding_model()
    vectors = active_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=float)


def rank_chunks_for_query(
    query: str,
    chunks: list[CVChunk],
    model=None,
    top_k: int = 3,
    min_similarity: float | None = None,
    chunk_embeddings: np.ndarray | None = None,
) -> list[RetrievedChunk]:
    if not query or not chunks or top_k <= 0:
        return []

    if chunk_embeddings is None:
        chunk_embeddings = encode_texts([chunk.text for chunk in chunks], model)
    if chunk_embeddings.size == 0:
        return []

    query_embedding = encode_texts([query], model)[0]
    similarities = np.matmul(chunk_embeddings, query_embedding)
    ranked_indices = np.argsort(similarities)[::-1][: min(top_k, len(chunks))]

    if min_similarity is None:
        configured_threshold = os.getenv("RAG_MIN_SIMILARITY", "0.15")
        min_similarity = float(configured_threshold)

    results: list[RetrievedChunk] = []
    for index in ranked_indices:
        score = float(similarities[index])
        if score < min_similarity:
            continue
        results.append(RetrievedChunk(chunk=chunks[int(index)], similarity=score))
    return results


def retrieve_requirements(
    requirements: list[JobRequirement],
    chunks: list[CVChunk],
    model=None,
    top_k: int = 3,
    min_similarity: float | None = None,
    chunk_embeddings: np.ndarray | None = None,
) -> list[RequirementRetrieval]:
    if not chunks:
        return [RequirementRetrieval(requirement=req, matches=[]) for req in requirements]

    if chunk_embeddings is None:
        chunk_embeddings = encode_texts([chunk.text for chunk in chunks], model)

    results: list[RequirementRetrieval] = []
    for requirement in requirements:
        matches = rank_chunks_for_query(
            requirement.text,
            chunks,
            model=model,
            top_k=top_k,
            min_similarity=min_similarity,
            chunk_embeddings=chunk_embeddings,
        )
        results.append(RequirementRetrieval(requirement=requirement, matches=matches))
    return results
