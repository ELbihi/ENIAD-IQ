from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from database import engine, Base
from routes.documents import router as doc_router

# Create all tables on startup
Base.metadata.create_all(bind=engine)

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