from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class AIAnalysisOut(BaseModel):
    doc_type:       str
    categorie:      str
    confidence:     str
    extracted_text: str
    error:          Optional[str]
    processed_at:   datetime

    class Config:
        from_attributes = True

class DocumentOut(BaseModel):
    id:          int
    filename:    str
    status:      str
    uploaded_at: datetime
    analysis:    Optional[AIAnalysisOut]

    class Config:
        from_attributes = True

class UploadResponse(BaseModel):
    message:     str
    document_id: int
    status:      str