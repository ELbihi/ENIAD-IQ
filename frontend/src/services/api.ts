/**
 * API service — wraps all calls to the FastAPI backend at http://localhost:8000.
 * Vite proxy rewrites /api/* → http://localhost:8000/* during development.
 */

import { DocumentData, DocumentEntities, MLClassification, SearchResult, DuplicateResult, SummaryResult } from "../types.js";

const BASE = "/api";

// ── confidence string → 0-1 number ───────────────────────────────────────────
const CONF_MAP: Record<string, number> = { high: 0.92, medium: 0.65, low: 0.35 };

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString("fr-FR", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}

// ── Map a raw backend DocumentOut → frontend DocumentData ─────────────────────
export function adaptDocument(d: any): DocumentData {
  const a = d.analysis;
  const statusMap: Record<string, DocumentData["status"]> = {
    done: "Traité",
    pending: "En cours",
    error: "Erreur",
  };
  return {
    id: String(d.id),
    name: d.filename,
    category: a?.categorie || "Autre",
    documentType: a?.doc_type || "autre",
    confidence: CONF_MAP[a?.confidence] ?? 0.5,
    date: formatDate(d.uploaded_at),
    size: formatSize(d.file_size || 0),
    status: statusMap[d.status] || "En cours",
    extractedText: a?.extracted_text || "",
    summary: a
      ? `Type: ${a.doc_type || "inconnu"} — Langue: ${a.language || "fr"} — ${a.char_count || 0} caractères`
      : "En attente de traitement…",
    entities: { persons: [], organizations: [], locations: [], dates: [] },
    mimeType: `application/${d.file_format || "pdf"}`,
  };
}

// ── Map NER response → DocumentEntities ──────────────────────────────────────
export function adaptNER(nerData: any): DocumentEntities {
  const persons: string[] = [];
  const organizations: string[] = [];
  const locations: string[] = [];
  const dates: string[] = [];

  for (const e of nerData.entities ?? []) {
    if (e.label === "PERSON") persons.push(e.text);
    else if (e.label === "ORG") organizations.push(e.text);
    else if (e.label === "LOC") locations.push(e.text);
    else if (e.label === "DATE") dates.push(e.text);
  }
  return { persons, organizations, locations, dates };
}

// ── API calls ─────────────────────────────────────────────────────────────────

export async function fetchDocuments(): Promise<DocumentData[]> {
  const res = await fetch(`${BASE}/documents/`);
  if (!res.ok) throw new Error(`GET /documents/ → ${res.status}`);
  const data: any[] = await res.json();
  return data.map(adaptDocument);
}

export async function fetchDocument(id: string | number): Promise<DocumentData> {
  const res = await fetch(`${BASE}/documents/${id}`);
  if (!res.ok) throw new Error(`GET /documents/${id} → ${res.status}`);
  return adaptDocument(await res.json());
}

export async function deleteDocument(id: string | number): Promise<void> {
  const res = await fetch(`${BASE}/documents/${id}`, { method: "DELETE" });
  if (!res.ok && res.status !== 204) throw new Error(`DELETE /documents/${id} → ${res.status}`);
}

export async function fetchStats(): Promise<any> {
  const res = await fetch(`${BASE}/documents/stats`);
  if (!res.ok) throw new Error(`GET /documents/stats → ${res.status}`);
  return res.json();
}

/** Upload a File and return the new document_id (status will be "pending"). */
export async function uploadDocument(file: File): Promise<number> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}/documents/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload failed: ${res.status}`);
  }
  const data = await res.json();
  return data.document_id as number;
}

/**
 * Poll GET /documents/{id} every 2 s until status is "done" or "error".
 * Resolves with the fully adapted DocumentData.
 */
export function pollUntilDone(
  id: number,
  onTick?: (status: string) => void
): Promise<DocumentData> {
  return new Promise((resolve, reject) => {
    const interval = setInterval(async () => {
      try {
        const doc = await fetchDocument(id);
        onTick?.(doc.status);
        if (doc.status === "Traité" || doc.status === "Erreur") {
          clearInterval(interval);
          if (doc.status === "Erreur") reject(new Error("Le traitement OCR a échoué."));
          else resolve(doc);
        }
      } catch (e) {
        clearInterval(interval);
        reject(e);
      }
    }, 2000);
  });
}

/** Fetch NER entities for a processed document. */
export async function fetchNER(id: string | number): Promise<DocumentEntities> {
  const res = await fetch(`${BASE}/documents/${id}/ner`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `NER failed: ${res.status}`);
  }
  return adaptNER(await res.json());
}
export async function fetchMLClassification(id: number): Promise<MLClassification> {
  const res = await fetch(`/api/documents/${id}/classify-ml`);
  if (res.status === 202) throw new Error("Document en cours de traitement");
  if (res.status === 503) throw new Error("Modèles ML non entraînés");
  if (!res.ok) throw new Error(`Erreur ${res.status}`);
  return res.json();
}

// ── ChromaDB vector search ────────────────────────────────────────────────────

export async function searchDocuments(
  query: string,
  limit = 5,
): Promise<SearchResult[]> {
  const res = await fetch(`${BASE}/documents/search?q=${encodeURIComponent(query)}&limit=${limit}`);
  if (!res.ok) throw new Error(`Search failed: ${res.status}`);
  return res.json();
}

export async function findDuplicates(
  docId: number,
  threshold = 0.90,
): Promise<DuplicateResult[]> {
  const res = await fetch(`${BASE}/documents/${docId}/duplicates?threshold=${threshold}`);
  if (!res.ok) throw new Error(`Duplicates failed: ${res.status}`);
  return res.json();
}

export async function findSimilar(
  docId: number,
  limit = 5,
): Promise<DuplicateResult[]> {
  const res = await fetch(`${BASE}/documents/${docId}/similar?limit=${limit}`);
  if (!res.ok) throw new Error(`Similar failed: ${res.status}`);
  return res.json();
}

export async function fetchSummary(
  docId: number,
  sentences = 3,
): Promise<SummaryResult> {
  const res = await fetch(`${BASE}/documents/${docId}/summarize?sentences=${sentences}`);
  if (res.status === 202) throw new Error("Document en cours de traitement");
  if (res.status === 404) throw new Error("Texte non disponible");
  if (!res.ok) throw new Error(`Résumé échoué: ${res.status}`);
  return res.json();
}