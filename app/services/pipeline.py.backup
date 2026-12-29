"""TalentLens CV pipeline with backward-compatible RAG integration."""

from app.extraction.extractor import extract_text
from app.extraction.merging_cv import extract_hybrid
from app.extraction.preprocess import split_section
from app.rag.rag_pipeline import run_rag_pipeline
from app.services.classifier import classify
from app.services.questions import generate_question
from app.services.summarizer import summarize


def process_cv(
    path: str,
    filename: str,
    position: str = "Not specified",
    job_description: str = "Not provided",
    candidate_id: str | None = None,
) -> dict:
    # Step 1: Extract text from the uploaded CV.
    raw = extract_text(path)

    # Step 2: Split the extracted text into CV sections.
    sections = split_section(raw)

    # Step 3: Extract structured CV information using rule-based + Gemini.
    cv = extract_hybrid(sections, raw, filename)

    # Step 4: Classify the candidate using the existing NLP classifier.
    category = classify(cv)

    # Step 5: Generate the general candidate summary.
    summary = summarize(cv)

    # Step 6: Run requirement-level RAG against the supplied job description.
    rag_result = run_rag_pipeline(
        cv=cv,
        job_description=job_description,
        position=position,
        candidate_id=candidate_id,
        raw_text=raw,
    )

    # Keep the previous question-generation feature as a fallback when RAG
    # cannot run (for example, no JD or no searchable CV chunks).
    if rag_result.get("status") == "completed":
        interview_questions = rag_result.get("interview_questions", [])
    else:
        legacy_questions = generate_question(cv, position, job_description)
        interview_questions = legacy_questions.model_dump().get("questions", [])

    return {
        "cv": cv.model_dump(),
        "category": category,
        "summary": summary.model_dump(),
        "rag_analysis": rag_result,
        "interview_questions": interview_questions,
    }
