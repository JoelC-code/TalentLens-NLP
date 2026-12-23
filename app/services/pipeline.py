from app.extraction.extractor import extract_text
from app.extraction.merging_cv import extract_hybrid
from app.extraction.preprocess import split_section
from app.services.classifier import classify
from app.services.questions import generate_question
from app.services.summarizer import summarize

def process_cv(path: str, filename: str, position: str = "Not specified", job_description: str = "Not provided") -> dict:
    # Step 1.1: Ekstraksi Dokumen
    raw = extract_text(path)
    # Step 1.2: Pra Pemrosesan Dokumen
    sections = split_section(raw)
    # Step 2 Ekstraksi Informasi Terstruktur (rule-based dan AI)
    cv = extract_hybrid(sections, raw, filename)
    # Step 3.1 Klasifikasi kandidat dengan Cosine Similarity
    category = classify(cv)
    # Step 3.2 Rangkuman Profil kandidat
    summary = summarize(cv)
    # Step 4 Pembuatan Pertanyaan Wawancara
    questions = generate_question(cv, position, job_description)
    
    return {
        "cv": cv.model_dump(),
        "category": category,
        "summary": summary.model_dump(),
        "interview_questions": questions.model_dump()["questions"],
    }