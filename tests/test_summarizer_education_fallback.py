import json

from app.extraction.schema import CVData, EducationBackground
from app.services import summarizer


def test_summary_fills_missing_education_summary_from_cv_data(monkeypatch):
    response = {
        "overview": "An informatics student with web development experience.",
        "key_skills": ["HTML", "CSS"],
        "experience_highlights": [],
        "education_summary": None,
        "notable_achievements": [],
    }
    monkeypatch.setattr(
        summarizer,
        "ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )
    cv = CVData(
        education=[
            EducationBackground(
                institution="Universitas Ciputra",
                degree="S1",
                field_of_study="Informatika",
                start_year=2024,
            )
        ]
    )

    result = summarizer.summarize(cv)

    assert result.education_summary == "S1 in Informatika at Universitas Ciputra (from 2024)"


def test_summary_keeps_existing_model_education_summary(monkeypatch):
    response = {
        "overview": "A candidate profile.",
        "key_skills": [],
        "experience_highlights": [],
        "education_summary": "Bachelor of Informatics at Universitas Ciputra.",
        "notable_achievements": [],
    }
    monkeypatch.setattr(
        summarizer,
        "ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )
    cv = CVData(
        education=[EducationBackground(institution="Universitas Ciputra", degree="S1")]
    )

    result = summarizer.summarize(cv)

    assert result.education_summary == "Bachelor of Informatics at Universitas Ciputra."


def test_summary_leaves_education_summary_empty_when_cv_has_no_education(monkeypatch):
    response = {
        "overview": "A candidate profile.",
        "key_skills": [],
        "experience_highlights": [],
        "education_summary": None,
        "notable_achievements": [],
    }
    monkeypatch.setattr(
        summarizer,
        "ask_gemini",
        lambda prompt, schema=None: json.dumps(response),
    )

    result = summarizer.summarize(CVData())

    assert result.education_summary is None
