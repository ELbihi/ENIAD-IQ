# Guide d'installation — Première utilisation

Ce guide explique comment cloner et lancer le projet pour la première fois.

---

## 1. Cloner le dépôt et basculer sur la branche

```bash
git clone https://github.com/aybsb/pfa_project.git
cd pfa_project
git checkout bbihi-changes
```

---

## 2. Prérequis

Vérifier que ces outils sont installés :

```bash
python --version   # 3.10 ou plus
node --version     # 18 ou plus
```

- Python : https://www.python.org/downloads/
- Node.js : https://nodejs.org/

---

## 3. Installer le backend (FastAPI)

```bash
cd backend
pip install -r Requirements.txt
python -m spacy download fr_core_news_md
```

---

## 4. Installer Tesseract OCR

### Windows

1. Télécharger l'installateur : https://github.com/UB-Mannheim/tesseract/wiki
   → choisir `tesseract-ocr-w64-setup-5.x.x.exe`
2. Pendant l'installation, cocher **"French language data"**
3. Si le pack français est absent, le télécharger manuellement :
   https://github.com/tesseract-ocr/tessdata/raw/main/fra.traineddata
   → copier dans `C:\Program Files\Tesseract-OCR\tessdata\`
4. Vérifier que `backend/ocr/stage3_ocr.py` contient bien :
   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

### Linux (Ubuntu/Debian)

```bash
sudo apt install tesseract-ocr tesseract-ocr-fra poppler-utils
```

---

## 5. Installer le frontend (React)

```bash
cd ../frontend
npm install
```

---

## 6. Lancer l'application

Ouvrir **deux terminaux**.

**Terminal 1 — Backend**
```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — Frontend**
```bash
cd frontend
npm run dev
```

Ouvrir le navigateur sur : **http://localhost:3000**

- Documentation API (Swagger) : http://localhost:8000/docs
- Documentation API (Redoc) : http://localhost:8000/redoc

---

## 7. Données déjà incluses (rien à faire)

| Élément | Statut |
|---|---|
| `backend/pfa.db` (SQLite, documents déjà uploadés) | ✅ Inclus dans le dépôt |
| `backend/chroma/` (index vectoriel ChromaDB) | ✅ Inclus dans le dépôt |
| Modèles `.pkl` (classification ML) | ❌ Non inclus (trop lourds) |

Si tu veux vectoriser tout le dataset de 7054 documents (`classified.jsonl`) au lieu des quelques documents déjà indexés :

```bash
cd backend
python index_dataset.py
```

Si tu as une base `pfa.db` existante mais pas encore indexée dans ChromaDB :

```bash
cd backend
python reindex_chroma.py
```

---

## 8. Problèmes fréquents

| Erreur | Solution |
|---|---|
| `TesseractNotFoundError` | Tesseract n'est pas installé ou pas dans le PATH |
| `fra.traineddata not found` | Pack langue française manquant, voir étape 4 |
| Port 8000 ou 3000 déjà utilisé | Un autre processus tourne déjà — le fermer avant de relancer |
| `ModuleNotFoundError: No module named 'sentence_transformers'` | Pas grave — ChromaDB utilise son propre modèle ONNX intégré, ce paquet n'est pas nécessaire |
| `ImportError: cannot import name 'process_file'` | Le fichier `ocr/stage3_ocr.py` est une ancienne version — vérifier qu'on a bien la version du dépôt |

---

## Stack technique

| Composant | Technologie |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Base de données | SQLite + SQLAlchemy |
| Base vectorielle | ChromaDB (ONNXMiniLM-L6-v2) |
| OCR | Tesseract 5 (fra) + pdfplumber |
| NER | spaCy `fr_core_news_md` |
| Résumé automatique | TextRank + TF-IDF |
| Frontend | React + TypeScript + Tailwind CSS + Vite |
| Serveur dev frontend | Express (proxy `/api` → FastAPI) |
