from app.extraction.schema import CVData
from app.rag.chunker import build_cv_chunks


def test_responsibility_uses_its_own_verified_text_not_entry_date():
    responsibility = "Designed and built an inventory management website."
    cv = CVData.model_validate(
        {
            "source_file": "candidate.pdf",
            "experience": [
                {
                    "title": "Treasurer",
                    "company": "Student Council",
                    "start_date": "2026-05",
                    "is_current": True,
                    "responsibilities": [responsibility],
                    # This entry-level evidence is a date, not evidence for the responsibility.
                    "evidence": "May 2026 – Present",
                }
            ],
        }
    )
    raw_text = (
        "Treasurer – Student Council\n"
        "May 2026 – Present\n"
        f"{responsibility}"
    )

    chunks = build_cv_chunks(cv, raw_text=raw_text, granular=True)
    responsibility_chunk = next(
        chunk for chunk in chunks
        if chunk.metadata.get("item_type") == "responsibility"
    )

    assert responsibility_chunk.source_quote == responsibility
    assert responsibility_chunk.source_quote != "May 2026 – Present"


def test_responsibility_quote_is_none_when_not_verifiable_in_raw_cv():
    cv = CVData.model_validate(
        {
            "experience": [
                {
                    "title": "Treasurer",
                    "responsibilities": ["Built a cloud deployment platform."],
                    "evidence": "May 2026 – Present",
                }
            ]
        }
    )
    chunks = build_cv_chunks(
        cv,
        raw_text="Treasurer\nMay 2026 – Present",
        granular=True,
    )
    responsibility_chunk = next(
        chunk for chunk in chunks
        if chunk.metadata.get("item_type") == "responsibility"
    )

    assert responsibility_chunk.source_quote is None


def test_skill_quote_is_the_exact_skill_when_present_in_raw_cv():
    cv = CVData.model_validate({"skills": ["Pengembangan Web Dasar"]})
    chunks = build_cv_chunks(
        cv,
        raw_text="Skills\nPengembangan Web Dasar\nMicrosoft Excel",
        granular=True,
    )
    skill_chunk = next(chunk for chunk in chunks if chunk.section == "skills")
    assert skill_chunk.source_quote == "Pengembangan Web Dasar"
