
# What's New in `bbihi-changes`

> Branch author: **Brahim Bbihi**
> Last updated: **June 2026**
> Base branch: `main`

This branch transforms the project from a standalone FastAPI backend into a **complete full-stack application** — React frontend fully wired to the Python backend, with AI-powered features running end-to-end.

---

## Overview of Changes

| Area | Before | After |
|---|---|---|
| Frontend data | Hardcoded mock arrays | Real API calls to FastAPI |
| Authentication | None | Login page with session storage |
| Document upload | Fake/simulated | Real OCR pipeline with live polling |
| NER | Static placeholder | spaCy `fr_core_news_md` live extraction |
| Search | SQL keyword filter only | ChromaDB semantic vector search |
| Summarization | None | TextRank + TF-IDF extractive summary |
| Duplicate detection | None | Cosine similarity via ChromaDB |

---

## New Files Added

### Backend

| File | Purpose |
|---|---|
| `backend/vector_store.py` | ChromaDB wrapper — semantic search, duplicate detection, similar docs |
| `backend/schemas.py` | Added `SearchResult`, `DuplicateResult`, `SummaryResult` Pydantic models |

### Frontend

| File | Purpose |
|---|---|
| `frontend/server.ts` | Rewrote Express server — removed mock data, added `/api` proxy to FastAPI |
| `frontend/src/services/api.ts` | All API calls: upload, poll, NER, search, summary, duplicates, similar |
| `frontend/src/components/Login.tsx` | Login page with email/password, remember me, session management |

---

## Modified Files

### Backend

**`backend/routes/documents.py`**
- Integrated `vector_store.py` — documents are indexed in ChromaDB after OCR
- Added 3 new endpoints (must appear **before** `/{doc_id}` to avoid routing conflict):
  - `GET /documents/search?q=&limit=5` — semantic search via ChromaDB
  - `GET /documents/{id}/duplicates?threshold=0.90` — near-duplicate detection
  - `GET /documents/{id}/similar?limit=5` — top-N similar documents
- Updated `/documents/{id}/summarize` — now enforces minimum 7 sentences, post-processes output into a single clean justified paragraph
- DELETE endpoint also removes the document from ChromaDB

### Frontend

**`frontend/src/App.tsx`**
- Split into `App()` (auth gate) and `AppShell()` (main layout)
- Checks `localStorage`/`sessionStorage` for session key
- Sidebar shows user avatar initial and logout button

**`frontend/src/components/Dashboard.tsx`**
- Donut chart now uses real category data from `GET /documents/stats`
- Each category slice has a distinct color (indigo, green, amber, red…)

**`frontend/src/components/Upload.tsx`**
- Real file upload: `POST /api/documents/upload`
- Polls `GET /api/documents/{id}` every 2 seconds until `status = done`
- Shows live progress steps during processing

**`frontend/src/components/DocumentsList.tsx`**
- Semantic search bar at the top (400ms debounce) powered by ChromaDB
- When search is active: hides the normal table, shows ranked results with similarity % badge and snippet
- "Effacer" button returns to the normal document table

**`frontend/src/components/DocumentDetail.tsx`**
- Added **"Résumé" tab**:
  - Slider (1–10) controls summary length — labels: *Résumé court / moyen / détaillé*
  - Output rendered as one clean justified paragraph (no bullet points, no line breaks)
  - Stats pills: phrases ratio, compression rate, method
  - Keyword chips extracted by TF-IDF
- Added **"Documents similaires" tab**:
  - Shows near-duplicates (similarity ≥ 90%) with color-coded badges
  - Shows top-5 semantically related documents

**`frontend/src/types.ts`**
- Added `SearchResult`, `DuplicateResult`, `SummaryResult` interfaces

---

## New API Endpoints

| Method | URL | Description |
|---|---|---|
| `GET` | `/documents/search?q=TEXT&limit=5` | Semantic search (ChromaDB) |
| `GET` | `/documents/{id}/duplicates?threshold=0.90` | Near-duplicate detection |
| `GET` | `/documents/{id}/similar?limit=5` | Top-N semantically related docs |
| `GET` | `/documents/{id}/summarize?sentences=3` | Extractive summary (TextRank+TF-IDF) |

All existing endpoints (`/upload`, `/`, `/{id}`, `/ner`, `/classify-ml`, `/stats`, `DELETE /{id}`) are **unchanged**.

---

## New Dependencies

### Python (add to `Requirements.txt`)
```
chromadb>=1.5.0
```
> `sentence-transformers` is **not needed** — ChromaDB uses its built-in `ONNXMiniLM-L6-v2` which runs without PyTorch.

### Node (already in `package.json`)
```
http-proxy-middleware
```

---

## How to Run

```bash
# Terminal 1 — Backend
cd backend
pip install -r Requirements.txt
python -m spacy download fr_core_news_md
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd frontend
npm install
npm run dev
```

App → **http://localhost:3000**
API → **http://localhost:8000**

---

## Important Notes for Contributors

1. **ChromaDB storage** is in `backend/chroma/` — this folder is gitignored. On a fresh clone, the vector store starts empty. Upload documents through the UI to populate it, or run `backfill_chroma.py` if you have existing SQLite records.

2. **`.pkl` model files** (`rf_pipeline.pkl`, `svm_pipeline.pkl`, `label_encoder.pkl`) are gitignored because they are binary and large. The ML classification endpoint (`/classify-ml`) needs them to be trained locally via the pipeline scripts.

3. **The Express server** (`server.ts`) proxies all `/api/*` requests to FastAPI on port 8000. Vite's own proxy config in `vite.config.ts` is not used in dev mode (Express wraps Vite as middleware), but it's kept for documentation.

4. **Route order matters** in `routes/documents.py` — the `/search`, `/{id}/duplicates`, and `/{id}/similar` routes must stay **before** the `/{doc_id}` catch-all or FastAPI will try to parse `"search"` as an integer and return 422.
