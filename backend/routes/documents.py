"""
backend/routes/documents.py — tous les endpoints

  POST   /documents/upload
  GET    /documents/
  GET    /documents/stats
  GET    /documents/search?q=&limit=5      ← NEW (semantic search via ChromaDB)
  GET    /documents/{id}
  GET    /documents/{id}/ner
  GET    /documents/{id}/classify-ml
  GET    /documents/{id}/summarize
  GET    /documents/{id}/duplicates        ← NEW
  GET    /documents/{id}/similar           ← NEW
  DELETE /documents/{id}
"""

import os
import sys
from pathlib import Path
from collections import Counter

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends, Query
from sqlalchemy.orm import Session

from database import get_db, SessionLocal
from models import Document, AIAnalysis
from schemas import DocumentOut, UploadResponse, StatsOut, NEROut, SearchResult, DuplicateResult, SummaryResult

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from ocr.stage3_ocr import process_file
from ocr.stage4_classify import classify
from ocr.ner import extract_entities
from ocr.classify_ml import get_ml_prediction
from ocr.summarize import get_summary

# ── ChromaDB vector store ─────────────────────────────────────────────────────
from vector_store import (
    add_document   as vs_add,
    search_documents as vs_search,
    find_duplicates  as vs_duplicates,
    find_similar     as vs_similar,
    delete_document  as vs_delete,
)

router = APIRouter(prefix="/documents", tags=["documents"])

UPLOAD_DIR         = "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}
MAX_FILE_SIZE      = 10 * 1024 * 1024


# ─── Background pipeline ──────────────────────────────────────────────────────

def process_document(doc_id: int, filepath: str):
    """OCR → Classification → SQLite commit → ChromaDB index."""
    db: Session = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            return

        ocr_result = process_file(Path(filepath))
        extracted  = ocr_result.get("text", "")
        clf        = classify(extracted)

        analysis = AIAnalysis(
            document_id       = doc_id,
            doc_type          = clf.get("predicted_type",      "autre"),
            categorie         = clf.get("predicted_categorie", "autre"),
            confidence        = clf.get("confidence",          "low"),
            extracted_text    = extracted[:5000],
            language          = ocr_result.get("language_detected", "fr"),
            char_count        = ocr_result.get("char_count", len(extracted)),
            extraction_method = ocr_result.get("extraction_method", ""),
            error             = None,
        )
        doc.status = "done"
        db.add(analysis)
        db.commit()

        # ── Index in ChromaDB (non-blocking, never crashes the pipeline) ──────
        if extracted.strip():
            vs_add(
                doc_id   = str(doc_id),
                text     = extracted,
                metadata = {
                    "filename": doc.filename,
                    "doc_type": clf.get("predicted_type", "autre"),
                    "language": ocr_result.get("language_detected", "fr"),
                },
            )

    except Exception as e:
        try:
            analysis = AIAnalysis(
                document_id=doc_id, doc_type="unknown", categorie="unknown",
                confidence="low", extracted_text="", error=str(e),
            )
            doc.status = "error"
            db.add(analysis)
            db.commit()
        except Exception:
            pass
    finally:
        db.close()


# ─── POST /documents/upload ───────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Format non supporté: {ext}. Acceptés : {', '.join(ALLOWED_EXTENSIONS)}")

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, "Fichier trop volumineux (max 10 MB)")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    filepath = os.path.join(UPLOAD_DIR, file.filename)
    with open(filepath, "wb") as f:
        f.write(contents)

    doc = Document(
        filename=file.filename, filepath=filepath,
        file_size=len(contents), file_format=ext.lstrip("."), status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(process_document, doc.id, filepath)

    return UploadResponse(
        message="Document reçu. Traitement OCR en cours…",
        document_id=doc.id,
        status="pending",
    )


# ─── GET /documents/stats ─────────────────────────────────────────────────────

@router.get("/stats", response_model=StatsOut, tags=["stats"])
def get_stats(db: Session = Depends(get_db)):
    docs  = db.query(Document).all()
    types = [
        d.analysis.doc_type for d in docs
        if d.analysis and d.analysis.doc_type not in ("unknown", None)
    ]
    return StatsOut(
        total   = len(docs),
        done    = sum(1 for d in docs if d.status == "done"),
        pending = sum(1 for d in docs if d.status == "pending"),
        error   = sum(1 for d in docs if d.status == "error"),
        by_type = dict(Counter(types)),
    )


# ─── GET /documents/search ────────────────────────────────────────────────────

@router.get("/search", response_model=list[SearchResult])
def semantic_search(
    q:     str = Query(..., min_length=1, description="Requête de recherche sémantique"),
    limit: int = Query(5, ge=1, le=20),
    db:    Session = Depends(get_db),
):
    """
    Recherche sémantique via ChromaDB.
    Retourne les documents les plus proches de la requête.
    """
    vector_hits = vs_search(q, n_results=limit)
    results = []
    for hit in vector_hits:
        try:
            doc_id = int(hit["doc_id"])
        except (ValueError, TypeError):
            continue
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            continue
        results.append(SearchResult(
            doc_id   = doc_id,
            filename = doc.filename,
            doc_type = doc.analysis.doc_type if doc.analysis else "inconnu",
            score    = hit["score"],
            snippet  = hit["snippet"],
        ))
    return results


# ─── GET /documents/ ──────────────────────────────────────────────────────────

@router.get("/", response_model=list[DocumentOut])
def list_documents(
    skip:   int = 0,
    limit:  int = 50,
    status: str = None,
    db:     Session = Depends(get_db),
):
    q = db.query(Document)
    if status:
        q = q.filter(Document.status == status)
    return q.order_by(Document.uploaded_at.desc()).offset(skip).limit(limit).all()


# ─── GET /documents/{id} ──────────────────────────────────────────────────────

@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(404, f"Document {doc_id} introuvable")
    return doc


# ─── GET /documents/{id}/ner ──────────────────────────────────────────────────

@router.get("/{doc_id}/ner", response_model=NEROut)
def get_document_ner(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:               raise HTTPException(404, "Document introuvable")
    if doc.status == "pending": raise HTTPException(202, "Traitement en cours")
    if doc.status == "error":   raise HTTPException(422, "OCR échoué")

    analysis = doc.analysis
    if not analysis or not analysis.extracted_text.strip():
        raise HTTPException(404, "Aucun texte extrait")

    try:
        ner = extract_entities(analysis.extracted_text)
    except RuntimeError as e:
        raise HTTPException(503, f"Modèle NER indisponible : {e}")
    except Exception as e:
        raise HTTPException(500, f"Erreur NER : {e}")

    return NEROut(doc_id=doc_id, filename=doc.filename,
                  doc_type=analysis.doc_type or "", **ner)


# ─── GET /documents/{id}/classify-ml ─────────────────────────────────────────

@router.get("/{doc_id}/classify-ml")
def get_ml_classification(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:               raise HTTPException(404, "Document introuvable")
    if doc.status == "pending": raise HTTPException(202, "Traitement en cours")
    if doc.status == "error":   raise HTTPException(422, "OCR échoué")

    analysis = doc.analysis
    if not analysis or not analysis.extracted_text.strip():
        raise HTTPException(404, "Aucun texte extrait")

    ml = get_ml_prediction(analysis.extracted_text)
    return {
        "doc_id":        doc_id,
        "filename":      doc.filename,
        "keyword_type":  analysis.doc_type,
        "ml_type":       ml["predicted_type"],
        "ml_confidence": ml["confidence"],
        "ml_score":      ml["confidence_score"],
        "model":         ml["model"],
        "top3":          ml["top3"],
        "agreement":     analysis.doc_type == ml["predicted_type"],
    }


# ─── GET /documents/{id}/summarize ───────────────────────────────────────────

@router.get("/{doc_id}/summarize", response_model=SummaryResult)
def get_document_summary(
    doc_id:    int,
    sentences: int = 3,
    db:        Session = Depends(get_db),
):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:               raise HTTPException(404, "Document introuvable")
    if doc.status == "pending": raise HTTPException(202, "Document en cours de traitement")
    if doc.status == "error":   raise HTTPException(422, "OCR échoué")

    analysis = doc.analysis
    if not analysis or not analysis.extracted_text.strip():
        raise HTTPException(404, "Aucun texte extrait disponible")

    n      = max(7, min(10, sentences))
    result = get_summary(analysis.extracted_text, n_sentences=n)

    raw       = result["summary"]
    paragraph = " ".join(raw.split())
    if paragraph and not paragraph.endswith("."):
        paragraph += "."
    result["summary"] = paragraph

    return {"doc_id": doc_id, "filename": doc.filename, "doc_type": analysis.doc_type, **result}


# ─── GET /documents/{id}/duplicates ──────────────────────────────────────────

@router.get("/{doc_id}/duplicates", response_model=list[DuplicateResult])
def get_duplicates(
    doc_id:    int,
    threshold: float = Query(0.90, ge=0.0, le=1.0),
    db:        Session = Depends(get_db),
):
    """
    Retourne les documents avec une similarité cosinus >= threshold.
    Utile pour détecter les doublons ou quasi-doublons.
    """
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(404, f"Document {doc_id} introuvable")

    hits = vs_duplicates(str(doc_id), threshold=threshold)
    results = []
    for hit in hits:
        try:
            did = int(hit["doc_id"])
        except (ValueError, TypeError):
            continue
        d = db.query(Document).filter(Document.id == did).first()
        if not d:
            continue
        results.append(DuplicateResult(
            doc_id           = did,
            filename         = d.filename,
            doc_type         = d.analysis.doc_type if d.analysis else "inconnu",
            similarity_score = hit["similarity_score"],
        ))
    return results


# ─── GET /documents/{id}/similar ─────────────────────────────────────────────

@router.get("/{doc_id}/similar", response_model=list[DuplicateResult])
def get_similar(
    doc_id: int,
    limit:  int = Query(5, ge=1, le=20),
    db:     Session = Depends(get_db),
):
    """Top-N documents les plus proches sémantiquement."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(404, f"Document {doc_id} introuvable")

    hits = vs_similar(str(doc_id), n_results=limit)
    results = []
    for hit in hits:
        try:
            did = int(hit["doc_id"])
        except (ValueError, TypeError):
            continue
        d = db.query(Document).filter(Document.id == did).first()
        if not d:
            continue
        results.append(DuplicateResult(
            doc_id           = did,
            filename         = d.filename,
            doc_type         = d.analysis.doc_type if d.analysis else "inconnu",
            similarity_score = hit["similarity_score"],
        ))
    return results


# ─── DELETE /documents/{id} ───────────────────────────────────────────────────

@router.delete("/{doc_id}", status_code=204)
def delete_document_endpoint(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(404, "Document introuvable")

    if doc.analysis:
        db.delete(doc.analysis)
    db.delete(doc)
    db.commit()

    # Remove from ChromaDB (safe even if not indexed)
    vs_delete(str(doc_id))
