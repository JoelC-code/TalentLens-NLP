"""Pydantic output schemas for evidence-grounded RAG analysis."""

from typing import Literal

from pydantic import BaseModel, Field


class RequirementDecision(BaseModel):
    requirement_id: str
    status: Literal["fulfilled", "partially_fulfilled", "not_found"]
    explanation: str
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class RAGInterviewQuestion(BaseModel):
    category: str
    question: str
    based_on: str
    requirement_id: str | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)


class RAGLLMResponse(BaseModel):
    overall_summary: str
    requirements: list[RequirementDecision] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    interview_questions: list[RAGInterviewQuestion] = Field(default_factory=list)
