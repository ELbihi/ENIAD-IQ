from pydantic import BaseModel
from datetime import datetime
from typing import Optional


# ─── Analysis ─────────────────────────────────────────────────────────────────

class AIAnalysisOut(BaseModel):
    doc_type:          str
    categorie:         str
    confidence:        str
    extracted_text:    str
    language:          Optional[str] = "fr"
    char_count:        Optional[int] = 0
    extraction_method: Optional[str] = ""
    error:             Optional[str] = None
    processed_at:      datetime

    class Config:
        from_attributes = True


# ─── Document ─────────────────────────────────────────────────────────────────

class DocumentOut(BaseModel):
    id:          int
    filename:    str
    file_size:   Optional[int]   = 0
    file_format: Optional[str]   = ""
    status:      str
    uploaded_at: datetime
    analysis:    Optional[AIAnalysisOut] = None

    class Config:
        from_attributes = True


class UploadResponse(BaseModel):
    message:     str
    document_id: int
    status:      str


# ─── Stats ────────────────────────────────────────────────────────────────────

class StatsOut(BaseModel):
    total:    int
    done:     int
    pending:  int
    error:    int
    by_type:  dict   # {"note_service": 42, "cours": 30, …}


# ─── NER ──────────────────────────────────────────────────────────────────────

class EntityOut(BaseModel):
    text:  str
    label: str     # PERSON | ORG | LOC | DATE | MISC
    start: int
    end:   int


class NEROut(BaseModel):
    doc_id:   int
    filename: str
    doc_type: Optional[str] = ""
    entities: list[EntityOut]
    counts:   dict           # {"PERSON": 2, "ORG": 1, …}
    total:    int
    model:    str


# ─── Vector search ────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    doc_id:   int
    filename: str
    doc_type: str
    score:    float    # cosine similarity 0.0 – 1.0
    snippet:  str      # first 200 chars of extracted text


class DuplicateResult(BaseModel):
    doc_id:           int
    filename:         str
    doc_type:         str
    similarity_score: float


# ─── Summary ──────────────────────────────────────────────────────────────────

class SummaryResult(BaseModel):
    doc_id:           int
    filename:         str
    doc_type:         str
    summary:          str
    sentences_used:   int
    total_sentences:  int
    compression_rate: str
    method:           str
    keywords:         list[str]