# Laravel integration notes

The FastAPI `/process` endpoint accepts multipart form fields:

- `file` (required PDF or DOCX)
- `position` (optional)
- `job_description` (optional; required for RAG)
- `candidate_id` (optional; recommended: pass the Laravel application or candidate ID)

Example local request:

```bash
curl -X POST http://127.0.0.1:8001/process \
  -F "file=@/path/to/candidate.pdf" \
  -F "position=Backend Developer" \
  -F "job_description=Proficient in Python.\nExperience developing REST APIs.\nKnowledge of SQL databases." \
  -F "candidate_id=application-123"
```

Suggested Laravel persistence mapping for `rag_analysis.indexed_chunks`:

| API field | Suggested DB field |
|---|---|
| `candidate_id` | `candidate_id` or `application_id` |
| `chunk_id` | `chunk_key` |
| `section` | `section` |
| `text` | `chunk_text` |
| `source_quote` | `source_quote` |
| `metadata` | `metadata_json` |

The Python SQLite store retains the vectors for local retrieval. If Laravel is the system of record, decide whether to store those embeddings in Laravel as JSON, add a vector-capable database, or keep the local SQLite store for the prototype. Do not assume the Laravel database receives the vectors automatically.

Suggested HR dashboard sections:

1. Candidate profile (`cv`)
2. Existing category (`category`)
3. General summary (`summary`)
4. Requirement-by-requirement match (`rag_analysis.requirements`)
5. Evidence excerpts (`evidence` and `retrieved_candidates`)
6. Interview questions (`interview_questions`)

Do not render `similarity` as a probability or hiring score. Keep HR review and final decisions human-controlled.
