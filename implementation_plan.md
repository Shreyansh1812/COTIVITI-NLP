# Cotiviti Project Implementation Plan

## Goal Description
Build an end‑to‑end clinical document processing pipeline named **Cotiviti Project**. The pipeline will:
1. Accept PDF uploads via a Streamlit UI.
2. Perform OCR using Docling.
3. Chunk extracted text with LlamaIndex.
4. Run clinical NLP extraction using a local LLM via LiteLLM + Instructor.
5. Score extraction confidence with Instructor + Pydantic.
6. Store results in ChromaDB for evidence linking.
7. Validate completeness with Pydantic validation.
8. Provide a reviewer dashboard (Streamlit) for visual inspection and feedback.

The solution will be built in Python, run on Windows, and use virtual‑environment isolation.

## User Review Required
> [!IMPORTANT]
> **Deployment Environment** – Primary: Local development with Docker Compose. Dockerized services for reproducibility; cloud‑ready for future Azure deployments.
>
> > **Scope**: Local execution, Dockerized services, cloud deployment considered later.
>
> > **Future**: Container hosting on Azure App Service / Azure Container Apps without code change.
>
> **Local LLM Model** – Use LiteLLM as abstraction, connect to the Groq API (API key via env var `GROQ_API_KEY`).
>
> **Privacy Measures** – No persistent PDF storage; extracted text kept in memory unless exported; temporary files auto‑deleted; API keys in environment variables; no authentication for MVP; synthetic/public medical docs only.
>
> **UI Design** – Enterprise healthcare analytics dashboard theme: clean, minimal, professional; light theme default with optional dark mode; colors: Deep Blue, White, Soft Gray, Green (success), Amber (warning), Red (missing evidence). Layout includes left navigation, upload area, central review dashboard, right evidence panel. Streamlit will use custom CSS for polished look.
>
> **Performance Targets** – Document size 1‑20 pages (max 50). Single‑user demo.
>
> > OCR latency < 10 s (20‑page doc).
> > NLP processing 10‑30 s.
> > Total end‑to‑end < 45 s.


## Open Questions
- **ChromaDB location** – Please confirm if a local folder (e.g., `data/chroma/`) is acceptable for the PoC.
- Versioning/audit logs are not required for the internship PoC.
- Confidence scores will be shown as raw numeric values with color cues (green/red).
- Export format will be JSON for demonstration; can add CSV later if needed.

## Proposed Changes
---
### Project Structure
- **[NEW] cotiviti_project/** – root package.
- **[NEW] cotiviti_project/app/** – Streamlit UI modules.
- **[NEW] cotiviti_project/pipeline/** – core processing steps.
- **[NEW] cotiviti_project/config/** – configuration (paths, model specs).
- **[NEW] requirements.txt** – Python dependencies.
- **[NEW] setup_env.ps1** – PowerShell script to create virtual environment and install deps.
- **[NEW] Dockerfile** – Container image for the app (Python base, copy source, install requirements, expose 8501).
- **[NEW] docker-compose.yml** – Compose file defining `app` service using the Dockerfile, mounting source code, and setting environment variables (e.g., `GROQ_API_KEY`).

### Core Components
#### 1. PDF Upload (Streamlit)
- **File:** `cotiviti_project/app/upload.py`
- Streamlit `file_uploader` with PDF validation.
- Store uploaded PDFs in `data/uploads/`.

#### 2. OCR Processing (Docling)
- **File:** `cotiviti_project/pipeline/ocr.py`
- Wrapper around `docling` to convert PDFs to searchable PDFs and plain text.

#### 3. Text Chunking (LlamaIndex)
- **File:** `cotiviti_project/pipeline/chunker.py`
- Use LlamaIndex `SimpleNodeParser` with configurable chunk size.

#### 4. Clinical NLP Extraction (LiteLLM + Instructor)
- **File:** `cotiviti_project/pipeline/nlp_extractor.py`
- Load local LLM via LiteLLM, define Instructor schemas for clinical entities.

#### 5. Confidence Scoring (Instructor + Pydantic)
- **File:** `cotiviti_project/pipeline/confidence.py`
- Wrap extraction results in Pydantic models that compute confidence metrics.

#### 6. Evidence Linking (ChromaDB)
- **File:** `cotiviti_project/pipeline/vector_store.py`
- Initialise a Chroma collection, embed chunks with a local embedding model, store metadata for linking.

#### 7. Completeness Checker (Pydantic validation)
- **File:** `cotiviti_project/pipeline/completeness.py`
- Validate that required clinical fields are present using Pydantic `RootValidator`.

#### 8. Dashboard Reviewer (Streamlit)
- **File:** `cotiviti_project/app/dashboard.py`
- Visualize extracted entities, confidence scores, and linked evidence.
- Provide edit/review actions that write back to the Chroma collection.

### Configuration & Utilities
- **File:** `cotiviti_project/config/settings.py` – central config (paths, model identifiers, thresholds).
- **File:** `cotiviti_project/utils/logger.py` – structured logging.
- **File:** `cotiviti_project/utils/embeddings.py` – helper to load embedding model (e.g., sentence‑transformers).

### Dependency List (requirements.txt)
```
streamlit
docling
llama-index
llama-index-embeddings-openai
liteLLM
instructor
pydantic
chromadb
sentence-transformers
python-dotenv
```
(Adjust versions as needed.)

### Development & Testing
- Add unit tests under `tests/` for each pipeline stage.
- Provide a sample PDF in `samples/` for quick local verification.

## Verification Plan
### Automated Tests
- Run `pytest` to ensure each module returns expected schema objects.
- Integration test executing the full pipeline on a sample PDF.

### Manual Verification
- Launch Streamlit UI (`streamlit run cotiviti_project/app/upload.py`).
- Upload a PDF, verify OCR text appears, chunks are created, NLP extraction shows entities, confidence scores are displayed, and evidence linking works.
- Check that completeness validator flags missing required fields.

---
*Please review the above plan and answer the highlighted open questions. Once approved, I will proceed to scaffold the project structure and install dependencies.*
