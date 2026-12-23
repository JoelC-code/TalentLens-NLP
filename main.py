import os
import tempfile

from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.services.pipeline import process_cv

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/process")
def process(file: UploadFile = File(...), position: str = Form("Not specified"), job_description: str = Form("Not provide")):
    filename = file.filename or "cv"
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(status_code=415, detail="Only PDF and DOCX are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
    
    try:
        return process_cv(tmp.name, filename, position, job_description)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Failed: {error}")
    finally:
        os.remove(tmp.name)