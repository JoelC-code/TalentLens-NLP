# TalentLens RAG quality-fix changelog

## Included in this revision

- `app/rag/requirements.py`
  - Ignores `Job Position` metadata.
  - Removes `Requirements` and `Responsibilities` headings even when they are joined to nearby text.
  - Handles inline bullets and the known final `.r` export artifact without trimming ordinary words.
  - Assigns sequential IDs after invalid text has been removed.

- `app/rag/evidence_guard.py`
  - Adds conservative evidence checks for Python, REST APIs, SQL, Git, troubleshooting, backend development, database management, development-team collaboration and web development.
  - Understands common English and Indonesian CV wording.
  - Distinguishes spreadsheet data handling from SQL/database-system experience.

- `app/rag/analyzer.py`
  - Applies the evidence guard after validating Gemini's cited chunk IDs.
  - Downgrades or rejects unsupported statuses and removes rejected evidence IDs from related interview questions.
  - Produces a deterministic count-based RAG summary from the validated outcomes.

- `app/rag/context_builder.py`
  - Adds explicit instructions against treating similar-but-different experiences as proof of a named technical skill.

- `app/services/summarizer.py`
  - Preserves a non-empty Gemini education summary.
  - Fills an empty education summary from structured CV education fields, but only when those fields exist.

- `tests/`
  - Adds regression tests for the IT Intern example, flattened headings, technical evidence checks, interview-question evidence filtering and the education-summary fallback.

## Verification

- `python3 -m compileall -q main.py app evaluation tests`
- `python3 -m pytest -q` — 46 tests passed in the add-on test environment.

The test suite uses mocks for Gemini and the embedding model where appropriate. Live API output and end-to-end Laravel integration still require testing in the user's local project.
