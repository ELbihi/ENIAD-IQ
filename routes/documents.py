import os, sys, shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Depends
from sqlalchemy.orm import Session
from database import get_db
from models import Document, AIAnalysis
from schemas import DocumentOut, UploadResponse

# Make the OCR folder importable
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from ocr.stage3_ocr import process_file
from ocr.stage4_classify import classify

router = APIRouter(prefix="/documents", tags=["documents"])

UPLOAD_DIR = "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}


def process_document(doc_id: int, filepath: str, db: Session):
    """Background task: run OCR + classification and save results."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        return
    try:
        # Stage 3 — extract text
        ocr_result = process_file(Path(filepath))
        extracted  = ocr_result.get("text", "")

        # Stage 4 — classify
        clf = classify(extracted)

        analysis = AIAnalysis(
            document_id    = doc_id,
            doc_type       = clf["predicted_type"],
            categorie      = clf["predicted_categorie"],
            confidence     = clf["confidence"],
            extracted_text = extracted[:5000],
            error          = None,
        )
        doc.status = "done"
    except Exception as e:
        analysis = AIAnalysis(
            document_id    = doc_id,
            doc_type       = "unknown",
            categorie      = "unknown",
            confidence     = "low",
            extracted_text = "",
            error          = str(e),
        )
        doc.status = "error"

    db.add(analysis)
    db.commit()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    # Validate extension
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Format non supporté: {ext}")

    # Validate size (max 10 MB)
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Fichier trop volumineux (max 10MB)")

    # Save file
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    filepath = os.path.join(UPLOAD_DIR, file.filename)
    with open(filepath, "wb") as f:
        f.write(contents)

    # Create DB record
    doc = Document(filename=file.filename, filepath=filepath, status="pending")
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # Launch pipeline in background
    background_tasks.add_task(process_document, doc.id, filepath, db)

    return UploadResponse(
        message="Document reçu, traitement en cours",
        document_id=doc.id,
        status="pending",
    )


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document introuvable")
    return doc


@router.get("/", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.query(Document).order_by(Document.uploaded_at.desc()).all()