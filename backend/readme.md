# PFA — Système Intelligent de Traitement de Documents

> Plateforme de traitement automatique de documents administratifs et pédagogiques francophones.
> Upload → OCR → Classification → Résultat

Projet de Fin d'Année — ENIAD Berkane · 2025-2026

---

## Aperçu

Ce système permet de :
- **Uploader** des documents PDF ou images (PNG, JPG, TIFF)
- **Extraire le texte** via OCR (Tesseract, langue française)
- **Classifier automatiquement** le document parmi 17 catégories (notes de service, comptes rendus, examens, attestations, PFA/PFE, etc.)
- **Consulter les résultats** via une interface web ou une API REST

---

## Stack technique

| Composant | Technologie |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Base de données | SQLite + SQLAlchemy |
| OCR | Tesseract 5 (fra) + pdfplumber |
| Classification | Keyword-based regex (17 catégories) |
| Frontend | HTML / CSS / JS (vanilla) |

---

## Prérequis système

- Python 3.10+
- Tesseract OCR 5.x (avec le pack de langue française)
- Git

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/votre-username/pfa-document-intelligence.git
cd pfa-document-intelligence
```

### 2. Installer les dépendances Python

```bash
pip install fastapi uvicorn sqlalchemy python-multipart aiofiles pdfplumber pytesseract Pillow pdf2image
```

### 3. Installer Tesseract OCR

**Windows :**
1. Télécharger l'installateur : https://github.com/UB-Mannheim/tesseract/wiki
   - Choisir `tesseract-ocr-w64-setup-5.x.x.exe`
   - Pendant l'installation, cocher **"French language data"**
2. Télécharger manuellement `fra.traineddata` si absent :
   https://github.com/tesseract-ocr/tessdata/raw/main/fra.traineddata
   → Copier dans `C:\Program Files\Tesseract-OCR\tessdata\`

**Linux (Ubuntu/Debian) :**
```bash
sudo apt install tesseract-ocr tesseract-ocr-fra poppler-utils
```

**macOS :**
```bash
brew install tesseract tesseract-lang
```

### 4. Configurer le chemin Tesseract (Windows uniquement)

Dans `Project/ocr/stage3_ocr.py`, vérifier que cette ligne est présente en haut du fichier :

```python
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

---

## Structure du projet

```
Project/
├── main.py                  ← Point d'entrée FastAPI
├── database.py              ← Connexion SQLite + SQLAlchemy
├── models.py                ← Entités : User, Document, AIAnalysis
├── schemas.py               ← Schémas Pydantic (réponses API)
├── routes/
│   └── documents.py         ← Endpoints : upload, get, list
├── ocr/
│   ├── stage3_ocr.py        ← Extraction texte (PDF natif + Tesseract)
│   └── stage4_classify.py   ← Classification par règles (17 catégories)
├── uploads/                 ← Fichiers uploadés (créé automatiquement)
├── frontend/
│   └── index.html           ← Interface web
└── pfa.db                   ← Base de données SQLite (créée automatiquement)
```

---

## Lancer le projet

```bash
cd Project
uvicorn main:app --reload
```

Le serveur démarre sur : http://localhost:8000

- **Interface web** : ouvrir `frontend/index.html` dans le navigateur
- **Documentation API (Swagger)** : http://localhost:8000/docs
- **Documentation API (Redoc)** : http://localhost:8000/redoc

---

## Endpoints API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/documents/upload` | Uploader un document (PDF/image) |
| `GET` | `/documents/` | Lister tous les documents |
| `GET` | `/documents/{id}` | Détail d'un document + résultat |

### Exemple — Upload

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@mon_document.pdf"
```

Réponse :
```json
{
  "message": "Document reçu, traitement en cours",
  "document_id": 1,
  "status": "pending"
}
```

### Exemple — Résultat

```bash
curl http://localhost:8000/documents/1
```

Réponse :
```json
{
  "id": 1,
  "filename": "note_service.pdf",
  "status": "done",
  "uploaded_at": "2026-05-09T10:00:00",
  "analysis": {
    "doc_type": "note_service_circulaire",
    "categorie": "administratif",
    "confidence": "high",
    "extracted_text": "MINISTÈRE DE L'ÉDUCATION...",
    "error": null,
    "processed_at": "2026-05-09T10:00:01"
  }
}
```

---

## Catégories de documents supportées

| Groupe | Catégories |
|---|---|
| Rapports & CR | `rapport_activite`, `rapport_etude`, `compte_rendu`, `proces_verbal` |
| Administratif | `note_service_circulaire`, `decision_administrative`, `correspondance_officielle`, `attestation_certificat`, `contrat_convention`, `appel_offres`, `formulaire_demande` |
| Pédagogique | `cours_polycope`, `td_tp`, `sujet_examen`, `rapport_pfa_pfe`, `emploi_du_temps` |
| Autre | `autre` |

---

## Pipeline complet (batch)

Pour traiter un lot de documents (dossier `generated/` ou `scraped/`) :

```bash
cd OCR

# OCR + classification en une commande
python run_pipeline.py --eval

# OCR seulement (si dataset.jsonl existe déjà)
python run_pipeline.py --skip-ocr

# Test rapide sur 50 documents
python run_pipeline.py --test
```

Résultats dans :
- `ocr_output/dataset.jsonl` — texte extrait
- `ocr_output/classified.jsonl` — texte + classification
- `logs/classification_report.json` — rapport avec accuracy

---

## Problèmes fréquents

**`TesseractNotFoundError`**
→ Tesseract n'est pas installé ou pas dans le PATH. Voir section Installation.

**`fra.traineddata not found`**
→ Le pack langue français est manquant. Télécharger `fra.traineddata` et le copier dans le dossier `tessdata/`.

**`ModuleNotFoundError: No module named 'Project'`**
→ VS Code a ajouté un préfixe `Project.` aux imports. Supprimer ce préfixe dans tous les fichiers `.py`.

**`ImportError: cannot import name 'process_file'`**
→ Le fichier `ocr/stage3_ocr.py` est l'ancienne version. Remplacer par la version du dépôt.

---

## Équipe

- **Brahim BIHI** — Backend, OCR Pipeline, Classification
- **ENIAD Berkane** — Projet de Fin d'Année 2025-2026

---

## Encadrant

Prof. **Redouane LHIADI** — ENIAD Berkane
