from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from database import engine, Base
from routes.documents import router as doc_router
from routes.auth import router as auth_router

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "RAG_Chatbot"))
from chatbot_routes import router as chatbot_router

# Pre-warm the e5 embedder at boot (downloads ~578MB on first run). Without this,
# the first upload's background OCR task triggers that download mid-request; if it
# fails/times out there, the failure is swallowed and the doc never gets indexed
# into rag_chunks_e5 — the chatbot then "doesn't know" newly uploaded documents.
try:
    from embeddings import get_embedder
    get_embedder()
except Exception as exc:
    print(f"[startup] e5 embedder warm-up failed (RAG indexing may fail until fixed): {exc}")

# Pre-warm mT5 at boot too — first /summarize call otherwise pays model load +
# CUDA init cost (~50s) instead of normal GPU inference (~6s).
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ocr"))
    from ocr.summarize import _load_mt5
    _load_mt5()
except Exception as exc:
    print(f"[startup] mT5 warm-up failed (falls back to TextRank until fixed): {exc}")

# Create all tables on startup
Base.metadata.create_all(bind=engine)

# ─── Lightweight migration: add columns to pre-existing tables ────────────────
# Base.metadata.create_all() only creates *missing* tables — it never alters
# tables that already exist. "folders" and "documents" predate the
# auto-organize feature, so add their new columns here if not present yet.
with engine.connect() as conn:
    migrations = {
        "folders": [
            ("categorie",    "ALTER TABLE folders ADD COLUMN categorie VARCHAR"),
            ("doc_type",     "ALTER TABLE folders ADD COLUMN doc_type VARCHAR"),
            ("auto_created", "ALTER TABLE folders ADD COLUMN auto_created BOOLEAN DEFAULT 0"),
        ],
        "documents": [
            ("folder_id", "ALTER TABLE documents ADD COLUMN folder_id INTEGER"),
        ],
    }
    for table, columns in migrations.items():
        existing_cols = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")}
        for col, ddl in columns:
            if col not in existing_cols:
                conn.exec_driver_sql(ddl)
    conn.commit()

app = FastAPI(
    title="PFA - Système de Traitement de Documents",
    description="Upload → OCR → Classification → NER → Résultat",
    version="2.0.0",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
# Allow React dev server (Vite :5173) and production build
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev
        "http://localhost:3000",   # CRA dev
        "http://127.0.0.1:5173",
        "*",                       # keep * for demo — restrict in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────
app.include_router(doc_router)
app.include_router(chatbot_router)
app.include_router(auth_router, prefix="/auth")

# ─── Serve uploaded files statically (for download/preview) ───────────────────
os.makedirs("uploads", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# ─── Root ─────────────────────────────────────────────────────────────────────
@app.get("/", tags=["health"])
def root():
    return {
        "projet":  "PFA Document Intelligence — ENIAD Berkane",
        "version": "2.0.0",
        "status":  "running",
        "pipeline": "Upload → OCR (Tesseract fra) → Classification → NER (spaCy)",
        "endpoints": [
            "POST /documents/upload",
            "GET  /documents/",
            "GET  /documents/{id}",
            "GET  /documents/{id}/ner",
            "GET  /documents/stats",
        ],
        "docs": "/docs",
    }


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}