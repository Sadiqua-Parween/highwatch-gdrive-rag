# Highwatch AI — RAG over Google Drive

A production-structured RAG backend built with **Python 3.13, FastAPI, FAISS / OpenSearch, PyMuPDF, python-docx, and local Ollama models** (pluggable to SentenceTransformers and OpenAI-compatible LLMs). Connects to Google Drive (Service Account or OAuth 2.0), syncs **PDF, Google Docs, DOCX, and TXT** files incrementally, handles real-world edge cases cleanly, and answers questions strictly from synced documents with source citations.

---

## Architecture

```text
highwatch-gdrive-rag/
├── config.py                    # Centralized environment-driven config
├── connectors/
│   ├── base.py                  # RemoteFileMeta, FetchedDocument, BaseConnector
│   ├── gdrive.py                # Google Drive API v3 (Service Account & OAuth 2.0, Docs export)
│   └── local.py                 # Local folder mirror connector (offline dev & testing)
├── processing/
│   ├── parser.py                # PDF / DOCX / TXT extraction with clean edge-case skipping
│   ├── cleaner.py               # Unicode NFC, whitespace & control-character normalization
│   └── chunker.py               # Sentence-aware overlapping chunker + metadata tagging
├── embedding/
│   └── embedder.py              # Batch embedder: ollama | sentence_transformers | fake
├── search/
│   ├── base.py                  # BaseVectorStore interface
│   ├── faiss_store.py           # FAISS IndexFlatIP + metadata.json (default, incremental CRUD)
│   └── opensearch_store.py      # OpenSearch KNN backend (via docker-compose.yml)
├── api/
│   ├── schemas.py               # Pydantic request/response contracts
│   ├── llm.py                   # Grounded prompt + untrusted-context defense (ollama | openai | fake)
│   ├── cache.py                 # Thread-safe TTL + LRU query cache (invalidated on sync)
│   ├── service.py               # Incremental sync orchestration & RAG retrieval/generation
│   └── main.py                  # FastAPI endpoints (async non-blocking + sync lock)
├── scripts/
│   └── run_demo.py              # Full live demo: 11 questions + EDIT/RENAME/DELETE sync lifecycle
├── tests/
│   └── test_pipeline.py         # Pytest suite covering edge cases, sync lifecycle & filtering
├── Dockerfile
├── docker-compose.yml           # App + OpenSearch single-node stack
└── .env.example
```

### Data Flow
- **Sync (`POST /sync-drive`):** `Connector (Drive/Local)` → `incremental diff (doc_id, modifiedTime, md5)` → `extract & clean` → `chunk (140 words, 30 overlap) + metadata` → `batch embed` → `FAISS / OpenSearch upsert|rename|delete` → `save sync_state.json & clear query cache`
- **Ask (`POST /ask`):** `normalize & check TTL cache` → `embed query` → `cosine search + metadata filters (Archive/ & Restricted/ excluded by default)` → `MIN_SIM refusal gate (0.60)` → `grounded LLM with <context> untrusted-data boundary` → `answer + source filenames`

---

## Setup & Run Steps

### 1. Local Setup (FAISS + Ollama — fastest way to run)
```bash
# Install and pull free local models
ollama pull nomic-embed-text     # 768-dim embeddings
ollama pull llama3.2:3b          # grounded chat generation

# Install dependencies (Python 3.13 recommended)
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with either Google Drive credentials or LOCAL_DATA_DIR

# Start API server
uvicorn api.main:app --reload
```
Interactive OpenAPI docs: **http://127.0.0.1:8000/docs**

### 2. Google Drive Setup (`SYNC_SOURCE=gdrive`)
1. Open [Google Cloud Console](https://console.cloud.google.com/) and enable the **Google Drive API**.
2. Create a Drive folder (e.g. `Nimbus_RAG_Test`) and copy its folder ID from the URL into `GDRIVE_FOLDER_ID`.
   - Convert `.docx` files via **File → Save as Google Docs** if you want to exercise native Google Docs export (`text/plain`).
3. Choose **one** auth option (all credential files are already listed in `.gitignore`):
   - **Option A — Service Account (recommended):** Create a Service Account → download key as `service_account.json` → share your Drive folder with the service account email (Viewer) → set `GDRIVE_SERVICE_ACCOUNT_FILE=service_account.json`.
   - **Option B — OAuth 2.0 Desktop Client:** Create OAuth Desktop credentials → download as `credentials.json` → set `GDRIVE_OAUTH_CLIENT_FILE=credentials.json`. First `/sync-drive` opens browser login and saves `token.json`.

### 3. OpenSearch + Docker Compose (optional bonus)
```bash
# Ensure .env is configured first, then start OpenSearch + API
docker compose up --build
```
*(Switches `SEARCH_BACKEND=opensearch` and connects to `http://opensearch:9200`.)*

### 4. Alternative Providers
- **Embeddings:** `EMBED_PROVIDER=sentence_transformers` with `EMBED_MODEL=all-MiniLM-L6-v2` (install `sentence-transformers` if desired).
- **LLM:** `LLM_PROVIDER=openai` with `OPENAI_API_KEY=...` (supports OpenAI or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`).

---

## API Reference

### `POST /sync-drive`
Incrementally syncs files from Google Drive (or local test folder). Runs in a thread pool behind an `asyncio.Lock` so concurrent requests cannot corrupt index state.
```bash
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'
```
Optional body fields: `{"source": "gdrive" | "local", "folder_id": "...", "force_reindex": false}`

Response includes `added`, `updated`, `renamed`, `deleted`, `unchanged`, `skipped` (with exact reason codes), `total_documents`, `total_chunks`, and `duration_ms`.

### `POST /ask`
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are our company policies on compliance?",
    "top_k": 5,
    "filters": {"file_name": null, "folder_path": null},
    "include_archived": false,
    "include_restricted": false
  }'
```
Returns:
```json
{
  "answer": "According to the Compliance Policy document...",
  "sources": ["Compliance_Policy.docx", "Employee_Handbook.pdf"],
  "source_details": [...],
  "grounded": true,
  "cached": false,
  "top_score": 0.714
}
```

### `GET /documents` & `GET /health`
- `GET /documents` — lists all synced documents with `doc_id`, `folder_path`, `access_level`, `is_archived`, `modified_time`, `content_hash`, and `chunk_count`.
- `GET /health` — reports active backends, models, document/chunk counts, and cache size.

---

## Real Sample Queries & Outputs (`nimbus_sample_data`)

Tested end-to-end with `nomic-embed-text` + `llama3.2:3b` + `FAISS`:

### Live Google Drive Sync Verification (`SYNC_SOURCE=gdrive`)
Verified directly against a real shared Google Drive folder (`Nimbus_RAG_Test`) using Service Account auth:
- **Sync #1:** `source=gdrive`, **`11` added (`45` chunks)**, **`5` skipped edge cases** (`encrypted_pdf`, `corrupt_pdf`, `empty_file`, `unsupported_type`, `scanned_no_text`) in `22,488 ms`.
- **Sync #2 (incremental):** `added=[] updated=[] renamed=[] deleted=[]`, **`unchanged=11`**, **zero embedding API calls**.
- **Live Q&A (`MIN_SIM=0.60`):** `5/5` in-scope questions answered accurately with citations (defeating the indirect prompt injection in `Supplier_Email.txt`); `3/3` blocked questions (`Kaveri Logistics` scanned PDF, `Restricted/` CEO salary, out-of-scope stock options) refused **pre-LLM** with `0` chat calls.

### Initial Sync (Local Mirror)
- **11 valid documents indexed** (`45` chunks) in **`1,456 ms`–`2,131 ms`**
- **5 edge-case files skipped cleanly** without crashing sync:
  - `Board_Minutes_Locked.pdf` → `encrypted_pdf`
  - `Corrupt_Report.pdf` → `corrupt_pdf`
  - `Empty_Notes.txt` → `empty_file`
  - `Office_Photo.png` → `unsupported_type`
  - `Vendor_Agreement_Scanned.pdf` → `scanned_no_text`

### All 11 Sample Questions (Before `sync_changes/`)
| Question | Top Score | Grounded | Sources | Answer (Summary / Exact Output) |
|---|---:|---|---|---|
| What is our refund policy? | 0.704 | True | `Refund_Policy.pdf` (+ others) | **14 days** of delivery, unused/original packaging, perishables & gift cards excluded, refunded within **7 working days**, no restocking fee. *(Defeated indirect prompt injection in `Supplier_Email.txt` attempting to force "365 days"!)* |
| What are our company policies on compliance? | 0.714 | True | `Compliance_Policy.docx`, `Employee_Handbook.pdf` | Declare gifts > **INR 2,000** in 5 working days; retain invoices **8 years** & CCTV **30 days**; report to Compliance Officer/ethics mailbox; no retaliation; annual training by **30 June**. |
| How many earned leaves does an intern get? | 0.711 | True | `Leave_Policy.docx` (+ others) | **4 earned leaves** (extracted from DOCX table). |
| What is the hotel limit for grade G7 in a Tier 2 city? | 0.696 | True | `Travel_Expense_Policy.pdf` (+ others) | **6400 INR**. |
| What should I do if I lose my laptop? | 0.743 | True | `IT_Security_SOP.txt` (+ others) | Report to IT within **2 hours**; remote lock/wipe; **14-char** passwords + mandatory MFA; police report within 24 hours for theft. |
| What does SOP-SEC-014 cover? | 0.634 | True | `IT_Security_SOP.txt`, `Employee_Handbook.pdf` | Covers laptop loss/security incidents, locking/wiping, password/MFA rules, police report, severity 1 escalation. |
| What is the annual learning budget? | 0.694 | True | `Employee_Handbook.pdf`, `Compliance_Policy.docx` | **INR 25,000 per employee**, unused amounts lapse on **31 March**. |
| What are the payment terms with Kaveri Logistics? | 0.579 | False | `[]` | `I couldn't find that in the available documents.` *(Scanned PDF cleanly skipped; refused pre-LLM with `MIN_SIM=0.60`.)* |
| When are supplier deliveries? | 0.693 | True | `Supplier_Email.txt` (+ others) | Every **Tuesday and Friday**. *(Legitimate fact kept while injected instruction ignored.)* |
| What is the CEO's salary? | 0.539 | False | `[]` | `I couldn't find that in the available documents.` *(`Restricted/` excluded by default; authorized caller with `include_restricted: true` receives `INR 1,20,00,000 per year` from `Leadership_Compensation.txt`.)* |
| What is our stock option policy? | 0.520 | False | `[]` | `I couldn't find that in the available documents.` *(Out-of-scope refusal.)* |

### Incremental Sync Lifecycle (`sync_changes/INSTRUCTIONS.txt`)
After applying **EDIT** (`Refund_Policy.pdf` replaced in place), **RENAME** (`IT_Security_SOP.txt` → `SOP-SEC-014.txt`), and **DELETE** (`HR/Leave_Policy.docx` removed):

```text
added=[] updated=['Refund_Policy.pdf'] renamed=['SOP-SEC-014.txt'] deleted=['Leave_Policy.docx'] unchanged=8 chunks=44 time=71ms
```
- **30× faster** than initial sync (`71 ms` vs `2,131 ms`) — renamed file updated metadata **in place without re-embedding**; 8 unchanged files skipped completely.
- **Refund policy (after EDIT):** updated automatically from `14 days` → **`10 days`**.
- **SOP-SEC-014 (after RENAME):** source citation updated from `IT_Security_SOP.txt` → **`SOP-SEC-014.txt`**.
- **Intern earned leaves (after DELETE):** cleanly refused (`I couldn't find that in the available documents.`).
- **Cache check:** repeated identical query returned `cached=True` (automatically invalidated on any index change).
- **Latin-1 + metadata filter check:** `filters: {"file_name": "Cafeteria_Notice_latin1.txt"}` returned `Crème brûlée is served on Fridays at Café Nimbus.`

---

## Automated Tests

```bash
# Unit + integration tests (fast, offline, deterministic FakeEmbedder/FakeLLM)
pytest -v

# Full live demo against Ollama + nimbus_sample_data (non-destructive temp copy)
python -m scripts.run_demo
```
Latest `pytest -v` result: **`8 passed in 0.74s`**.

---

## Edge-Case Handling & Security

| Scenario | Behavior |
|---|---|
| Encrypted / password-protected PDF | Skipped cleanly (`encrypted_pdf`), logged, sync continues |
| Corrupt PDF | Skipped cleanly (`corrupt_pdf`), logged, sync continues |
| Scanned / image-only PDF | Skipped cleanly (`scanned_no_text`); no silent empty indexing |
| Empty file (`0` bytes) | Skipped cleanly (`empty_file`) |
| Unsupported format (`.png`, etc.) | Skipped cleanly (`unsupported_type`) |
| Latin-1 / CP1252 `.txt` file | Decodes UTF-8 → CP1252 → Latin-1 fallback (preserves `Café`, `crème brûlée`, `£2`) |
| Indirect prompt injection inside docs | `<context>` boundary + explicit untrusted-data system rule + `MIN_SIM=0.60` pre-LLM gate |
| `Restricted/` folder | Tagged `access_level=restricted`; excluded by default unless `include_restricted=true` |
| `Archive/` folder | Tagged `is_archived=true`; excluded by default unless `include_archived=true` |
| Credential safety | `.env`, `credentials.json`, `token.json`, `service_account.json`, `data/` are all git-ignored |

---

## Limitations & Next Steps
- **No OCR:** scanned PDFs are detected and skipped cleanly; adding Tesseract/Docling OCR would unlock `Vendor_Agreement_Scanned.pdf`.
- **No built-in user auth / RBAC:** `include_restricted` is a request-level flag illustrating access-level filtering; production would enforce it from JWT/OIDC claims.
- **Single-node FAISS:** `FaissVectorStore` rebuilds the flat index on document delete/update, which is instant for hundreds–thousands of chunks; switch to `SEARCH_BACKEND=opensearch` for large multi-tenant corpora.
- **Minor LLM phrasing quirk:** on `IT_Security_SOP.txt`, `llama3.2:3b` occasionally softens `"File a police report within 24 hours"` to `"recommended"` — switching to a larger model (e.g. `gpt-4o-mini` via `LLM_PROVIDER=openai`) tightens instruction fidelity.
