"""End-to-end RAG pipeline for matching one candidate CV to a job description."""

import hashlib
import logging
import os

from app.rag.analyzer import analyze_with_gemini
from app.rag.chunker import build_cv_chunks
from app.rag.context_builder import build_rag_prompt
from app.rag.requirements import parse_job_requirements
from app.rag.retriever import encode_texts, retrieve_requirements
from app.rag.store import SQLiteChunkStore, persistence_enabled
from app.services.embedding_model import get_embedding_model, get_embedding_model_name

logger = logging.getLogger(__name__)


def _resolve_candidate_id(
    candidate_id: str | None,
    chunks: list,
    source_file: str | None,
) -> str:
    if candidate_id and candidate_id.strip():
        return candidate_id.strip()
    fingerprint_source = "\n".join(chunk.text for chunk in chunks)
    if not fingerprint_source:
        fingerprint_source = source_file or "empty-cv"
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()[:24]
    return f"cv-{fingerprint}"


def run_rag_pipeline(
    cv,
    job_description: str,
    position: str = "Not specified",
    candidate_id: str | None = None,
    raw_text: str | None = None,
    model=None,
    persist: bool | None = None,
    top_k: int | None = None,
) -> dict:
    """Run chunking, embedding, persistence, retrieval and grounded generation.

    `model` and `persist` are injectable for tests. Production calls normally
    leave them unset and use the shared model loader and .env configuration.
    """
    requirements = parse_job_requirements(job_description)
    if not requirements:
        return {
            "status": "skipped",
            "reason": "A job description with at least one requirement is required for RAG.",
            "candidate_id": candidate_id,
            "requirements": [],
            "indexed_chunks": [],
        }

    chunks = build_cv_chunks(
        cv,
        candidate_id=candidate_id,
        raw_text=raw_text,
        granular=True,
    )
    if not chunks:
        return {
            "status": "no_cv_chunks",
            "reason": "No searchable CV information was extracted.",
            "candidate_id": candidate_id,
            "requirements": [
                {
                    "requirement_id": item.requirement_id,
                    "requirement": item.text,
                    "status": "not_found",
                    "explanation": "No searchable CV information was available.",
                    "evidence": [],
                    "retrieved_candidates": [],
                }
                for item in requirements
            ],
            "indexed_chunks": [],
            "interview_questions": [],
        }

    active_model = model or get_embedding_model()
    model_name = get_embedding_model_name()
    resolved_candidate_id = _resolve_candidate_id(
        candidate_id,
        chunks,
        getattr(cv, "source_file", None),
    )
    for chunk in chunks:
        chunk.candidate_id = resolved_candidate_id

    chunk_embeddings = encode_texts([chunk.text for chunk in chunks], active_model)

    should_persist = persistence_enabled() if persist is None else persist
    store_status = "request_only"
    if should_persist:
        try:
            store = SQLiteChunkStore()
            store.replace_candidate_chunks(
                resolved_candidate_id,
                chunks,
                chunk_embeddings,
                model_name,
            )
            stored_chunks, stored_embeddings = store.get_candidate_chunks(
                resolved_candidate_id,
                model_name,
            )
            if stored_chunks and len(stored_chunks) == len(chunk_embeddings):
                chunks = stored_chunks
                chunk_embeddings = stored_embeddings
                store_status = "saved_to_sqlite"
            else:
                store_status = "save_failed_fallback_to_request_data"
        except Exception:
            logger.exception("Could not persist RAG chunks; continuing with request data.")
            store_status = "save_failed_fallback_to_request_data"

    configured_top_k = top_k if top_k is not None else int(os.getenv("RAG_TOP_K", "3"))
    if configured_top_k < 1:
        raise ValueError("RAG_TOP_K must be a positive integer.")
    retrievals = retrieve_requirements(
        requirements,
        chunks,
        model=active_model,
        top_k=configured_top_k,
        chunk_embeddings=chunk_embeddings,
    )

    prompt = build_rag_prompt(position, job_description, retrievals)
    analysis, interview_questions = analyze_with_gemini(
        prompt, requirements, retrievals
    )

    return {
        "status": "completed",
        "candidate_id": resolved_candidate_id,
        "position": position,
        "retrieval_method": "Sentence Transformer embeddings + cosine similarity",
        "embedding_model": model_name,
        "top_k": configured_top_k,
        "persistence": store_status,
        "overall_summary": analysis["overall_summary"],
        "requirements": analysis["requirements"],
        "strengths": analysis["strengths"],
        "gaps": analysis["gaps"],
        "interview_questions": interview_questions,
        "indexed_chunks": [chunk.to_dict() for chunk in chunks],
    }
