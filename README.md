# TalentLens RAG Add-on

This is an integration add-on for the existing `JoelC-code/TalentLens-NLP` FastAPI project. It adds requirement-level CV retrieval and evidence-grounded job matching while reusing the current `CVData` schema, Gemini helper (`ask_gemini`) and Sentence Transformer model.

## Latest fixes in this package

This revision includes the following quality fixes after reviewing an actual TalentLens API response:

- **Evidence mapping:** responsibility and achievement chunks now use their own text as the evidence candidate. An experience-level quote such as an employment date is no longer copied onto every responsibility. Quotes are returned only when the supplied text can be verified in the extracted original CV text; otherwise `source_quote` is `null`.
- **Job-description parsing:** supports multiline bullets, numbered bullets, inline bullets, sentence-style descriptions and labelled comma-separated skill lists. It removes `Job Position`, `Requirements` and `Responsibilities` headings even when a form/export joins them to adjacent text. It also cleans the known final `.r` copy/paste artifact without trimming normal words. The supplied IT Intern example is regression-tested to produce exactly nine criteria.
- **Technical evidence guard:** the server checks explicit evidence for named skills after retrieval. Google Sheets/Excel is not accepted as SQL evidence; operating cameras/OBS is not automatically troubleshooting; general vendor or committee coordination is not software-development-team experience; and a website project without backend details is only partial evidence for backend development. English and Indonesian CV phrasing is supported for these checks.
- **Grounded analysis:** only the requirements parsed by the server are assessed. Unknown/duplicate requirement IDs are ignored. A requirement with no retrieved matches, no valid evidence IDs, or only unrelated retrieved evidence is forced to `not_found`. Interview questions are not allowed to keep evidence IDs that the analyzer rejected.
- **Education summary fallback:** if Gemini leaves `education_summary` empty while structured education entries exist, the updated summarizer builds the field from extracted institution, degree, field, dates and grade. Existing non-empty model summaries are preserved.
- **Deterministic RAG summary:** the RAG `overall_summary` now counts the validated fulfilled/partial/not-found statuses instead of trusting a free-form model claim.
- **Strengths and gaps:** these are now derived from the validated requirement results rather than accepted as free-form model claims, preventing Gemini from adding requirements that HR did not provide.
- **Interview questions:** RAG questions must map to a known requirement. Questions about documented/partially documented requirements must cite retrieved chunk IDs; questions about missing evidence are framed as clarification questions.
- **Regression tests:** the package includes tests for these fixes in addition to the original RAG tests.

The package does not claim that retrieval or generated analysis is accurate without a labelled dataset and human evaluation. Similarity cutoffs must be calibrated using the evaluation dataset, not chosen as a hiring threshold.

## What this package adds

1. Shared CV chunk construction: `app/rag/chunker.py`. The classifier uses the broad chunk format it previously used; RAG uses more granular skill, experience, project, education, certification, language and achievement chunks.
2. Job-description requirement parsing: each meaningful bullet/line/sentence receives a stable `REQ-###` ID.
3. Embedding generation: uses the existing `EMBEDDING_MODEL` setting and a shared model cache so the classifier and RAG do not independently load separate model instances.
4. Requirement-level retrieval: cosine similarity retrieves up to `RAG_TOP_K` CV chunks for each requirement.
5. Chunk storage: optional local SQLite persistence stores candidate ID, chunk ID, section, extracted chunk text, verified source quote, metadata, embedding and embedding-model name.
6. Gemini analysis: the LLM receives the job description plus retrieved evidence and returns `fulfilled`, `partially_fulfilled` or `not_found` for each requirement, plus interview questions.
7. Evidence guard: Gemini may only cite chunk IDs that were actually retrieved. Unsupported IDs are discarded. A fulfilled/partially fulfilled decision without a valid evidence ID is downgraded to `not_found`.
8. Evaluation tools: TF-IDF vs Sentence Transformer retrieval metrics, plus human-rating aggregation for LLM without RAG vs LLM with RAG.

## Compatibility assumptions

The integration files are based on the repository code inspected for this package:

- `app/extraction/schema.py` defines `CVData`, `Experience`, `EducationBackground`, `Project`, `Certification` and related Pydantic models.
- `app/services/llm.py` exposes `ask_gemini(prompt, schema=None)` and accepts a Pydantic v2 model schema.
- Existing extraction and question-generator modules remain in place. This revision includes a replacement `app/services/summarizer.py` with an education-summary fallback.
- The project uses Python 3.10+ and Pydantic 2.

The add-on does not replace `app/services/llm.py`, `.env` secrets, extraction files or the original question generator. It does replace `app/services/summarizer.py`, so back up any local changes to that file before extracting the ZIP.

## Installation / integration

1. Stop Uvicorn with `Control + C`.
2. Back up the files that will be replaced:

   ```bash
   cp main.py main.py.before-rag.backup
   cp app/services/pipeline.py app/services/pipeline.py.before-rag.backup
   cp app/services/classifier.py app/services/classifier.py.before-rag.backup
   cp app/services/summarizer.py app/services/summarizer.py.before-rag-quality-fix.backup
   ```

3. Extract this ZIP into the root of your existing `TalentLens-NLP` repository, allowing the package's `app/`, `main.py`, `evaluation/`, `tests/` and `storage/` paths to merge with your project.
4. Keep your existing `.env`. Copy the values from `.env.rag.example` into it if you want to use the defaults. Do not replace or share `GEMINI_API_KEY`.
5. Install only the evaluation/test additions if they are missing:

   ```bash
   python3 -m pip install -r requirements-rag.txt
   ```

   Your existing FastAPI, Uvicorn, PyMuPDF, python-docx, google-genai, Sentence Transformers and Pydantic installations should remain available.

6. Check syntax:

   ```bash
   python3 -m compileall -q main.py app
   ```

7. Run the tests:

   ```bash
   python3 -m pytest -q
   ```

   The included package regression suite should report **46 passed** in its standalone test environment.

8. Start the API:

   ```bash
   python3 -m uvicorn main:app --reload --port 8001
   ```

9. Open `http://127.0.0.1:8001/docs`, execute `POST /process`, and supply a CV, position and job description. `candidate_id` is optional but should be supplied by Laravel as a stable application/candidate identifier when available.

## API response changes

The existing keys remain:

- `cv`
- `category`
- `summary`
- `interview_questions`

A new key is added:

- `rag_analysis`

When a job description is supplied, `rag_analysis` contains:

- `status`: `completed`, `skipped` or `no_cv_chunks`
- `candidate_id`
- `retrieval_method`, `embedding_model`, `top_k`, `persistence`
- `overall_summary`
- `requirements`: requirement status, explanation, selected evidence and retrieved candidates
- `strengths` and `gaps`, derived from validated requirement outcomes
- `indexed_chunks`: chunks with source section, metadata and a verified quote when the extracted quote appears in the raw extracted CV text

For a completed RAG request, the top-level `interview_questions` are generated from the retrieved context. If RAG is skipped or there are no searchable chunks, the existing question generator is used as a fallback.

The endpoint accepts an optional `candidate_id` form field. Existing callers that do not send it remain compatible; the RAG service generates a stable content fingerprint as a fallback identifier.

## SQLite chunk persistence and privacy

By default, `RAG_PERSIST_CHUNKS=true` writes CV-derived chunks and embeddings to `storage/rag_chunks.sqlite3`. This provides a simple persistent local vector store for the ALP prototype without adding a hosted vector database. The database stores extracted candidate information and must be treated as sensitive personal data.

- For a stateless local test, set `RAG_PERSIST_CHUNKS=false`.
- For local persistence, keep the database out of Git. `storage/.gitignore` excludes SQLite database files.
- For deployment, restrict file/database access, define retention/deletion rules, and consider moving persistence to the Laravel database or an approved vector store with appropriate access controls.
- Pass the real candidate/application ID from Laravel in `candidate_id`; otherwise the service uses a one-way content fingerprint, not a Laravel record ID.

## Important retrieval/evidence behavior

- Similarity is a retrieval ranking signal, not a probability, candidate score or hiring recommendation.
- A `not_found` result means no supporting information was found in the CV, not that the candidate definitely lacks the skill.
- Only the evidence candidate for that specific chunk is considered. For responsibilities and achievements, the item text itself is checked against the extracted source text; an unrelated entry-level date is never reused. Only exact evidence strings that can be found in the extracted source text are returned in `source_quote`. If a quote cannot be verified, it is left as `null`; the extracted structured chunk remains available with its section metadata.
- The LLM is instructed to cite retrieved chunk IDs. The server validates these IDs against actual retrieval results before returning evidence, then applies an additional direct-skill check for specific technical requirements. Interview questions only retain evidence IDs that survived this check.
- A website-development project can support general web-development experience, but does not prove backend/server-side implementation by itself. Spreadsheet-based data handling can be shown as adjacent experience for a general database-management task, but is not counted as SQL/database-system experience.
- The education summary fallback uses only fields that have already been extracted into the CV structure. If extraction misses an education detail, the fallback cannot recreate it.
- Human HR review remains necessary. The system must not make the hiring decision.

## Evaluation: retrieval baseline

The proposal's retrieval baseline is TF-IDF + cosine similarity. The RAG retriever uses Sentence Transformer embeddings + cosine similarity.

1. Create a JSONL dataset using `evaluation/dataset/retrieval_template.jsonl` as the format.
2. For every requirement, annotate `relevant_chunk_ids` manually. These are ground-truth labels and must not be generated by the system being evaluated.
3. Run:

   ```bash
   python3 -m evaluation.evaluate_retrieval \
     --dataset evaluation/dataset/your_dataset.jsonl \
     --top-k 3
   ```

4. The script reports macro Precision@K and Recall@K for both methods.

The included template is synthetic and is only a format example; it is not a valid research evaluation dataset.

## Evaluation: analysis baseline

The proposal compares LLM without RAG against LLM with RAG. Use the same CV/JD cases for both systems and have human reviewers rate accuracy, relevance and completeness from 1 to 5.

- `evaluation/dataset/analysis_ratings_template.csv` shows the required columns.
- `evaluation/evaluate_analysis.py` calculates mean scores and the RAG-minus-baseline difference.
- `evaluation/baseline_llm.py` can produce a no-retrieval baseline from the full extracted CV text:

  ```bash
  python3 -m evaluation.baseline_llm \
    --input evaluation/dataset/baseline_case.json \
    --output evaluation/dataset/baseline_result.json
  ```

  The input JSON needs `position`, `job_description` and `cv_text` fields. The same rubric and reviewer instructions should be used for RAG and no-RAG results.

## Configuration

```env
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
RAG_TOP_K=3
RAG_MIN_SIMILARITY=0.15
RAG_PERSIST_CHUNKS=true
RAG_STORE_PATH=storage/rag_chunks.sqlite3
```

`RAG_MIN_SIMILARITY` is an initial retrieval cutoff that should be tuned using your labeled evaluation dataset. It is not a calibrated confidence threshold. `RAG_TOP_K` controls the maximum number of chunks passed as retrieval candidates for each requirement.

## What is not included

- Laravel frontend/database integration code: the Python API returns candidate IDs and indexed chunk data, but the Laravel team must save and display them in its own schema/dashboard.
- OCR for scanned/image-only PDFs.
- A trained classifier or a validated classification accuracy claim.
- A production hosted vector database. The included SQLite vector store is for the current prototype; the in-request retrieval itself uses Sentence Transformer vectors and cosine similarity.
- An automatic hiring recommendation or candidate ranking decision.

## Troubleshooting

- `GEMINI_API_KEY is missing`: check that the existing `app/services/llm.py` loads `.env` and that the key is present locally. Never paste the key into chat or commit it.
- Gemini 429/503: these are API quota/availability errors. Retry according to the existing Gemini client configuration; RAG cannot remove upstream API outages.
- `No module named sklearn`: install `requirements-rag.txt`; scikit-learn is used only by the evaluation baseline.
- `No module named sentence_transformers`: install the existing project dependencies and allow the configured embedding model to download on first use.
- `rag_analysis.status == skipped`: send a job description containing actual skill/experience requirements. A title alone, such as `Web Developer`, is not enough for requirement-level retrieval.
- `rag_analysis.status == no_cv_chunks`: inspect the extracted structured CV output; the RAG module cannot retrieve information that extraction did not produce.
