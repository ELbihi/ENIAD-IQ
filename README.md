# DocIntelligence — PFA ENIAD Berkane 2025-2026

Plateforme d'intelligence documentaire : upload de documents administratifs/pédagogiques marocains → OCR → classification (17+ types) → NER → résumé automatique (mT5) → recherche sémantique → chatbot RAG → organisation automatique en dossiers, avec accès basé sur les rôles (Administrateur / Professeur).

## Stack technique

| Composant | Technologie |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Base de données | SQLite + SQLAlchemy |
| Base vectorielle | ChromaDB (collections `documents` + `rag_chunks_e5`) |
| OCR | Tesseract 5 (fra) + pdfplumber |
| Classification | Règles regex (17 types) + ML (SVM/RandomForest) |
| NER | spaCy `fr_core_news_md` |
| Résumé automatique | mT5 (`csebuetnlp/mT5_multilingual_XLSum`) avec fallback TextRank+TF-IDF |
| Chatbot RAG | Groq (Llama 3.3) + embeddings multilingual-e5-small (ONNX) |
| Frontend | React + TypeScript + Tailwind CSS + Vite |
| Serveur dev frontend | Express (proxy `/api` → FastAPI) |

## 1. Cloner le dépôt

```bash
git clone https://github.com/aybsb/pfa_project.git
cd pfa_project
git checkout bbihi-changes
```

## 2. Prérequis

```bash
python --version   # 3.10 ou plus
node --version      # 18 ou plus
```

- Python : https://www.python.org/downloads/
- Node.js : https://nodejs.org/
- Tesseract OCR (voir étape 4)
- (Optionnel, recommandé) GPU NVIDIA pour accélérer le résumé mT5

## 3. Installer le backend

```bash
cd backend
pip install -r Requirements.txt
python -m spacy download fr_core_news_md
```

### GPU NVIDIA (optionnel mais recommandé)

Par défaut, `pip install` installe la version CPU de PyTorch. Le résumé mT5 fonctionne sur CPU mais est nettement plus lent. Si vous avez une carte NVIDIA :

```bash
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Vérifier :
```bash
python -c "import torch; print(torch.cuda.is_available())"   # doit afficher True
```

> Note : `transformers` doit être en version `4.46.3` (déjà fixée dans `Requirements.txt`) — des versions plus récentes ne sont pas compatibles avec torch 2.6.

## 4. Installer Tesseract OCR

### Windows
1. Télécharger : https://github.com/UB-Mannheim/tesseract/wiki → `tesseract-ocr-w64-setup-5.x.x.exe`
2. Pendant l'installation, cocher **"French language data"**
3. Si absent : télécharger https://github.com/tesseract-ocr/tessdata/raw/main/fra.traineddata et le copier dans `C:\Program Files\Tesseract-OCR\tessdata\`

### Linux (Ubuntu/Debian)
```bash
sudo apt install tesseract-ocr tesseract-ocr-fra poppler-utils
```

## 5. Configurer le chatbot RAG (Groq)

```bash
cd backend/RAG_Chatbot
cp .env.example .env
```

Éditer `.env` et renseigner votre propre clé (gratuite sur https://console.groq.com) :
```
GROQ_API_KEY=votre_clé_ici
GROQ_MODEL=llama-3.3-70b-versatile
```

Sans cette clé, l'app fonctionne normalement — seul `/chatbot/ask` renverra une erreur 503.

## 6. Entraîner le classifieur ML (optionnel)

Le classement par règles (`stage4_classify.py`) fonctionne sans rien faire. Pour activer aussi le classifieur ML (SVM+RandomForest, utilisé par l'onglet "ML" dans l'UI) :

```bash
cd backend
python ocr/classify_ml.py --train --data ocr/ocr_output/classified.jsonl
```

Sans modèle entraîné, l'onglet ML renvoie une erreur 503 — tout le reste fonctionne.

## 7. Installer le frontend

```bash
cd frontend
npm install
```

## 8. Lancer l'application

Deux terminaux.

**Terminal 1 — Backend**
```bash
cd backend
uvicorn main:app --reload --port 8000
```

**Terminal 2 — Frontend**
```bash
cd frontend
npm run dev
```

Ouvrir : **http://localhost:5173** (ou le port affiché par Vite)

- Swagger : http://localhost:8000/docs
- Redoc : http://localhost:8000/redoc

## 9. Connexion (comptes de démo)

| Email | Mot de passe | Rôle |
|---|---|---|
| `admin@eniad.ma` | `admin2026` | Administrateur — accès à tous les types de documents |
| `prof@eniad.ma` | `prof2026` | Professeur — types administratifs sensibles masqués (facture, contrat, décision, etc.) |

## 10. Données déjà incluses

| Élément | Statut |
|---|---|
| `backend/pfa.db` (SQLite) | ✅ inclus |
| `backend/chroma/` (index vectoriel) | ✅ inclus |
| `backend/models/*.pkl` (classifieur ML) | ❌ non inclus — voir étape 6 |
| `backend/ocr/generated/`, `backend/ocr/scraped/` (dataset brut) | ❌ non inclus (volumineux) |

Scripts utilitaires (génération/réindexation dataset) : voir `backend/scripts/README.md`.

## 11. Problèmes fréquents

| Erreur | Solution |
|---|---|
| `TesseractNotFoundError` | Tesseract non installé / pas dans le PATH |
| `fra.traineddata not found` | Pack langue française manquant — voir étape 4 |
| Port 8000/5173 déjà utilisé | Fermer le processus existant avant de relancer |
| `torch.cuda.is_available()` → `False` malgré un GPU NVIDIA | Vous avez la build CPU de torch — voir étape 3 |
| `AttributeError: module 'torch' has no attribute 'float8_e8m0fnu'` | Version de `transformers` trop récente pour votre torch — réinstaller `transformers==4.46.3` |
| mT5 très lent au premier résumé | Normal — le modèle se charge en mémoire une seule fois au démarrage du serveur (warm-up dans `main.py`) ; les résumés suivants sont rapides |
| Chatbot renvoie 503 | `GROQ_API_KEY` manquante — voir étape 5 |
| Onglet "ML" renvoie 503 | Classifieur non entraîné — voir étape 6 |
