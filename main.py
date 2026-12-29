"""FastAPI entry point; candidate_id is optional for older Laravel clients."""

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.services.pipeline import process_cv

app = FastAPI(title="TalentLens NLP API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process")
def process(
    file: UploadFile = File(...),
    position: str = Form("Not specified"),
    job_description: str = Form("Not provided"),
    candidate_id: str = Form(""),
):
    filename = file.filename or "cv"
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX are supported",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
        temporary_file.write(file.file.read())
        temporary_path = temporary_file.name

    try:
        return process_cv(
            temporary_path,
            filename,
            position,
            job_description,
            candidate_id=candidate_id or None,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Failed: {error}")
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
