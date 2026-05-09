from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base

class User(Base):
    __tablename__ = "users"

    id        = Column(Integer, primary_key=True, index=True)
    username  = Column(String, unique=True, index=True)
    email     = Column(String, unique=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    documents = relationship("Document", back_populates="owner")


class Document(Base):
    __tablename__ = "documents"

    id          = Column(Integer, primary_key=True, index=True)
    filename    = Column(String)
    filepath    = Column(String)
    status      = Column(String, default="pending")  # pending | done | error
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    user_id     = Column(Integer, ForeignKey("users.id"), nullable=True)

    owner    = relationship("User", back_populates="documents")
    analysis = relationship("AIAnalysis", back_populates="document", uselist=False)


class AIAnalysis(Base):
    __tablename__ = "ai_analysis"

    id           = Column(Integer, primary_key=True, index=True)
    doc_type     = Column(String)       # e.g. note_service
    categorie    = Column(String)       # e.g. administratif
    confidence   = Column(String)       # high / medium / low
    extracted_text = Column(Text)
    error        = Column(String, nullable=True)
    processed_at = Column(DateTime, default=datetime.utcnow)
    document_id  = Column(Integer, ForeignKey("documents.id"))

    document = relationship("Document", back_populates="analysis")