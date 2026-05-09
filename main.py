from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database import engine, Base
from routes.documents import router as doc_router

# Create all tables on startup
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="PFA - Système de Traitement de Documents",
    description="Upload → OCR → Classification → Résultat",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(doc_router)

@app.get("/")
def root():
    return {
        "projet": "PFA Document Intelligence",
        "status": "running",
        "pipeline": "Upload → OCR (Tesseract fra) → Nettoyage → Classification",
        "endpoints": [
            "POST /documents/upload",
            "GET  /documents/{id}",
            "GET  /documents/",
        ]
    }