# TalentLens RAG quality fixes — installation guide

This ZIP is an updated **add-on/replacement bundle** for the RAG package previously installed in `TalentLens-NLP`. It is not a complete copy of the entire Git repository. Extract it into the repository root so the provided files merge into the existing project.

## 1. Stop Uvicorn and back up files

In the Terminal running Uvicorn, press `Control + C`.

From the TalentLens-NLP repository root:

```bash
cp main.py main.py.before-rag-quality-fix.backup
cp app/services/pipeline.py app/services/pipeline.py.before-rag-quality-fix.backup
cp app/services/classifier.py app/services/classifier.py.before-rag-quality-fix.backup
cp app/services/summarizer.py app/services/summarizer.py.before-rag-quality-fix.backup
```

Back up existing RAG files too. If a file does not exist yet, skip only that command:

```bash
cp app/rag/chunker.py app/rag/chunker.py.before-quality-fix.backup
cp app/rag/requirements.py app/rag/requirements.py.before-quality-fix.backup
cp app/rag/context_builder.py app/rag/context_builder.py.before-quality-fix.backup
cp app/rag/analyzer.py app/rag/analyzer.py.before-quality-fix.backup
cp app/rag/evidence_guard.py app/rag/evidence_guard.py.before-quality-fix.backup
```

## 2. Extract the ZIP into the project root

Assuming the ZIP is in Downloads:

```bash
cd ~/Desktop/AI/TalentLens-NLP
unzip -o ~/Downloads/TalentLens-RAG-Addon-Quality-Fix.zip -d .
```

Keep your existing `.env` and `GEMINI_API_KEY`. This ZIP does not include or replace your secrets. Do not paste the API key into chat or commit it to Git.

## 3. Run syntax checks and tests

```bash
python3 -m compileall -q main.py app evaluation tests
python3 -m pytest -q
```

The updated add-on test suite should report **46 passed** in the standalone package test environment. The tests mock Gemini and the embedding model where appropriate. They check code logic, not live Gemini availability or the real-world quality of every generated analysis.

## 4. Check the exact IT Intern Job Description parser output

Run this in the project root before uploading the CV:

```bash
python3 - <<'PY'
from app.rag.requirements import parse_job_requirements

job_description = """Job Position: IT Intern

Requirements:
- Basic knowledge of Python programming.
- Understanding of REST API development.
- Knowledge of SQL databases.
- Familiarity with Git version control.
- Understanding of web development.
- Ability to troubleshoot technical issues.

Responsibilities:
- Assist in developing backend applications.
- Support database management.
- Collaborate with the development team."""

for requirement in parse_job_requirements(job_description):
    print(requirement.requirement_id, requirement.text)
PY
```

It should print exactly nine criteria, from `REQ-001` to `REQ-009`. The words `Job Position`, `Requirements` and `Responsibilities` should not appear as separate requirement text.

## 5. Restart the API and re-run the same analysis

```bash
python3 -m uvicorn main:app --reload --port 8001
```

Open `http://127.0.0.1:8001/docs`, execute `POST /process`, and upload the same CV with:

- Position: `IT Intern`
- Job Description: the exact nine-line example above
- Candidate ID: optional; use the same stable ID when provided by Laravel

Use the same CV and Job Description as the previous run so you can compare the output before and after the fix. Check that `rag_analysis.requirements` contains nine items with IDs `REQ-001` through `REQ-009`.

The analyzer now checks more than semantic similarity. It should not count Google Sheets/Excel as SQL, normal equipment operation as troubleshooting, or general vendor/committee coordination as collaboration with a software development team. A website project without explicit backend details may only be partial evidence for a backend requirement. The updated summarizer also fills `summary.education_summary` from already extracted education fields if Gemini leaves it blank.

## 6. What the tests do not prove

The 46 tests are unit/regression tests, many using mocked Gemini and embedding results. They do not prove that the live Gemini response will always be correct, and they do not replace evaluation with a manually labelled CV/JD dataset. After the local API test, inspect each returned `evidence[].source_quote` and verify that it supports the exact requirement. `not_found` means the CV does not document the requirement; it does not prove that the candidate lacks the skill.

Laravel integration, OCR for scanned/image-only PDFs, and production deployment/security configuration are still separate tasks. Human HR review is required; the tool must not make hiring decisions.
