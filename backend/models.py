from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base


class User(Base):
    __tablename__ = "users"

    id         = Column(Integer, primary_key=True, index=True)
    username   = Column(String, unique=True, index=True)
    email      = Column(String, unique=True, index=True)
    role       = Column(String, default="user")   # user | admin | supervisor
    created_at = Column(DateTime, default=datetime.utcnow)

    documents = relationship("Document", back_populates="owner")


class Document(Base):
    __tablename__ = "documents"

    id          = Column(Integer, primary_key=True, index=True)
    filename    = Column(String, nullable=False)
    filepath    = Column(String, nullable=False)
    file_size   = Column(Integer, default=0)        # bytes
    file_format = Column(String, default="")        # pdf | png | jpg …
    status      = Column(String, default="pending") # pending | done | error
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    user_id     = Column(Integer, ForeignKey("users.id"), nullable=True)

    owner    = relationship("User", back_populates="documents")
    analysis = relationship("AIAnalysis", back_populates="document", uselist=False)


class AIAnalysis(Base):
    __tablename__ = "ai_analysis"

    id             = Column(Integer, primary_key=True, index=True)
    doc_type       = Column(String, default="autre")      # note_service | cours | …
    categorie      = Column(String, default="autre")      # administratif | pédagogique | …
    confidence     = Column(String, default="low")        # high | medium | low
    extracted_text = Column(Text,   default="")
    language       = Column(String, default="fr")         # fr | ar | en
    char_count     = Column(Integer, default=0)
    extraction_method = Column(String, default="")        # pdfplumber | tesseract
    error          = Column(String, nullable=True)
    processed_at   = Column(DateTime, default=datetime.utcnow)
    document_id    = Column(Integer, ForeignKey("documents.id"), nullable=False)

    document = relationship("Document", back_populates="analysis")