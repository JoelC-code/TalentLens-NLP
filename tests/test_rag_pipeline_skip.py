from app.extraction.schema import CVData
from app.rag.rag_pipeline import run_rag_pipeline


def test_rag_skips_when_job_description_is_empty():
    result = run_rag_pipeline(
        CVData(),
        job_description="",
        model=object(),
        persist=False,
    )
    assert result["status"] == "skipped"
    assert result["requirements"] == []
