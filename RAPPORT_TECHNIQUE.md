# DocIntelligence — Rapport Technique Complet

> Documentation technique exhaustive du projet, basée sur une lecture intégrale du code source. Chaque section référence les fichiers, fonctions et variables exacts.

---

## 1. ARCHITECTURE GLOBALE

```
Navigateur
   │  http://localhost:5173 (Vite) ou via server.ts en prod
   ▼
Express (frontend/server.ts)
   │  proxy /api/* → http://localhost:8000/*
   ▼
FastAPI (backend/main.py) :8000
   │
   ├── routes/documents.py   (router, prefix "/documents")
   ├── routes/auth.py        (router, prefix "/auth")
   └── RAG_Chatbot/chatbot_routes.py (router, prefix "/chatbot")
```

Au démarrage (`backend/main.py`) :
1. `sys.path.insert(...)` ajoute `RAG_Chatbot/` au path pour pouvoir importer `chatbot_routes`.
2. **Pré-chauffage de l'embedder e5** (`embeddings.get_embedder()`) — évite que le premier upload déclenche le téléchargement du modèle (~578 Mo) en plein traitement.
3. **Pré-chauffage de mT5** (`ocr.summarize._load_mt5()`) — évite que le premier résumé paie ~50 s de chargement modèle + init CUDA au lieu de ~6 s d'inférence normale.
4. `Base.metadata.create_all(bind=engine)` crée les tables manquantes.
5. Migration légère manuelle : ajoute les colonnes `categorie`, `doc_type`, `auto_created` sur `folders` et `folder_id` sur `documents` si absentes (`Base.metadata.create_all` ne modifie jamais les tables existantes).
6. CORS ouvert sur `localhost:5173`, `localhost:3000`, `127.0.0.1:5173`, et `*`.
7. Montage de `app.include_router(doc_router)`, `app.include_router(chatbot_router)`, `app.include_router(auth_router, prefix="/auth")`.
8. `app.mount("/uploads", StaticFiles(directory="uploads"))` sert les fichiers déposés statiquement.

**Flux type d'une requête** : Browser → Express proxy → FastAPI route → fonction métier (OCR/classify/NER/résumé) → SQLAlchemy (`SessionLocal`/`get_db`) → SQLite (`pfa.db`) et/ou ChromaDB (`vector_store.py` ou `RAG_Chatbot/rag_store.py`) → réponse JSON (souvent via un schéma Pydantic dans `schemas.py`).

---

## 2. STOCKAGE DES DONNÉES

### 2.1 SQLite (`pfa.db`)

Défini dans `backend/database.py` : `SQLALCHEMY_DATABASE_URL = "sqlite:///./pfa.db"`, moteur créé avec `connect_args={"check_same_thread": False}` (nécessaire car FastAPI utilise des threads pour les endpoints synchrones). `SessionLocal = sessionmaker(...)`, `get_db()` est un générateur qui yield une session puis la ferme (`finally: db.close()`).

Tables définies dans `backend/models.py` :

| Table | Colonnes | Relations |
|---|---|---|
| `roles` | `id, name, description` | `users` (back_populates `role_obj`) |
| `users` | `id, username, email, role, role_id, created_at` | `role_obj`, `documents`, `folders`, `audit_logs` |
| `audit_logs` | `id, action, details, created_at, user_id` | `user` |
| `folders` | `id, name, parent_id, owner_id, created_at, categorie, doc_type, auto_created` | `owner`, `parent`/`children` (auto-référence), `documents` |
| `tags` | `id, name` | — |
| `document_tags` | `id, document_id, tag_id` | — |
| `categories` | `id, nom` | `sous_types` |
| `sous_types` | `id, nom, categorie_id` | `categorie` |
| `documents` | `id, filename, filepath, file_size, file_format, status, uploaded_at, user_id, folder_id` | `owner`, `folder`, `analysis` (1-1, `uselist=False`), `nlp_results`, `reports`, `search_index` |
| `ai_analysis` | `id, doc_type, categorie, confidence, extracted_text, language, char_count, extraction_method, error, processed_at, document_id` | `document` |
| `nlp_results` | `id, document_id, task, model_name, result_json, score, created_at` | `document`, `entities` |
| `entities` | `id, nlp_result_id, text, label, start_char, end_char` | `nlp_result` |
| `search_index` | `id, document_id (unique), chroma_doc_id, chroma_rag_chunks, indexed, indexed_at` | `document` |
| `reports` | `id, title, report_type, file_path, document_id, created_at` | `document` |

`status` de `Document` : `pending` → `done` ou `error`. `confidence` de `AIAnalysis` est une chaîne (`high`/`medium`/`low`), pas un float.

**Constantes de contrôle d'accès** (toujours dans `models.py`) :
```python
class UserRole:
    ADMIN     = "admin"
    PROFESSOR = "professor"

PROFESSOR_BLOCKED_TYPES = {
    "decision_administrative", "contrat_convention", "appel_offres",
    "formulaire_demande", "note_service_circulaire", "correspondance_officielle",
    "attestation_certificat", "facture",
}
```

**Ce qui est écrit lors d'un upload** : une ligne `Document` (status `pending`) est créée immédiatement dans `upload_document()`. Une fois le traitement de fond terminé, `process_document()` ajoute une ligne `AIAnalysis` liée et met `Document.status = "done"` (ou crée une `AIAnalysis` d'erreur et met `status = "error"`).

### 2.2 ChromaDB (`chroma/`)

Deux collections **indépendantes**, dans le même dossier persistant `backend/chroma/` :

#### Collection `"documents"` (`backend/vector_store.py`)
- `CHROMA_DIR = Path(__file__).parent / "chroma"`, `COLLECTION_NAME = "documents"`.
- Embedding : `chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2()` — modèle anglais intégré à ChromaDB, **aucune dépendance PyTorch**.
- `metadata={"hnsw:space": "cosine"}`.
- `add_document(doc_id, text, metadata)` fait un `_collection.upsert(ids=[doc_id], documents=[text[:10_000]], metadatas=[...])` — le texte est tronqué à 10 000 caractères.
- `doc_id` pour les documents uploadés = `str(document_id)` SQLite (ex. `"3"`).
- `doc_id` pour le corpus d'entraînement en vrac (indexé via `scripts/index_dataset.py`) = forme `"dataset_4582"` — **absent de SQLite**.
- `search_documents(query, n_results)` fait un `_collection.query(query_texts=[query], ...)`, convertit la distance cosinus en score : `score = round(1.0 - dist, 4)`.
- `find_duplicates(doc_id, threshold=0.90)` récupère le texte source puis cherche les 20 documents les plus proches, filtre ceux avec `score >= threshold`.
- `find_similar(doc_id, n_results=5)` — même principe sans seuil, top-N (en demandant `n_results+1` pour pouvoir exclure le document lui-même).
- `delete_document(doc_id)` et `document_exists(doc_id)` complètent l'API.

#### Collection `"rag_chunks_e5"` (`backend/RAG_Chatbot/rag_store.py`)
- Même dossier `CHROMA_DIR` (`backend/chroma/`), mais collection distincte.
- **Aucune embedding function attachée** (`embedding_function=None`) — les embeddings sont calculés explicitement via `embeddings.py` puis passés directement, pour respecter les préfixes asymétriques E5 (`"passage: "` pour les documents, `"query: "` pour les questions).
- Modèle : `intfloat/multilingual-e5-small` exporté en ONNX par le projet Xenova, chargé via `onnxruntime` (voir §4.4 et `embeddings.py`).
- `add_chunks_batch(ids, texts, metadatas)` : `get_embedder().embed(texts, is_query=False)` puis `_collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=...)`. Toutes les valeurs de métadonnées sont converties en `str()`.
- Métadonnées stockées pour un chunk d'upload : `filename, doc_type, language, source="upload", upload_doc_id, chunk_index, total_chunks`.
- `delete_by_upload(upload_doc_id)` supprime tous les chunks dont `upload_doc_id` correspond (filtre `where={"upload_doc_id": str(upload_doc_id)}`).

**doc_id — la distinction clé** : `"3"` (numérique) = document uploadé via l'app, présent en SQLite (table `documents`). `"dataset_4582"` = document du corpus brut d'entraînement, jamais en SQLite. Cette distinction est gérée explicitement dans `GET /documents/search` (voir §4.5).

### 2.3 Système de fichiers (`uploads/`)

- `UPLOAD_DIR = "uploads"` dans `routes/documents.py`.
- `upload_document()` fait `os.makedirs(UPLOAD_DIR, exist_ok=True)`, puis `filepath = os.path.join(UPLOAD_DIR, file.filename)` — **le nom de fichier original est conservé tel quel** (pas de renommage, pas d'UUID).
- Le contenu est écrit avec `open(filepath, "wb").write(contents)`.
- Servi statiquement via `app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")` dans `main.py` — accessible à `http://localhost:8000/uploads/<filename>`.
- Risque implicite : deux uploads avec le même nom de fichier s'écrasent (pas de déduplication de nom).

---

## 3. WORKFLOW COMPLET D'UN UPLOAD

1. **Upload.tsx** — l'utilisateur dépose un fichier dans la zone drag-and-drop (`handleDrop`) ou via `triggerFileBrowser()`. `selectFile(file)` stocke le `File` dans `selectedFile`. Au clic sur "Lancer l'Analyse", `handleRunAnalysis()` s'exécute.

2. **`uploadDocument(selectedFile)`** dans `api.ts` : construit un `FormData`, `POST /api/documents/upload` avec `headers: authHeaders()` (pas de `Content-Type` explicite, le navigateur le gère pour `FormData`).

3. **FastAPI reçoit** (`upload_document` dans `routes/documents.py`) :
   - Valide l'extension via `os.path.splitext(file.filename)[-1].lower()` contre `ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff"}` → `400` sinon.
   - Lit le contenu (`await file.read()`), vérifie `len(contents) > MAX_FILE_SIZE` (`10 * 1024 * 1024`) → `400` sinon.
   - Écrit le fichier sur disque.
   - Crée la ligne `Document(filename=..., filepath=..., file_size=..., file_format=..., status="pending")`, `db.commit()`, `db.refresh(doc)`.
   - `background_tasks.add_task(process_document, doc.id, filepath)`.
   - Retourne immédiatement `UploadResponse(message="Document reçu...", document_id=doc.id, status="pending")` avec `status_code=202`.

4. **Tâche de fond `process_document(doc_id, filepath)`** (toujours `routes/documents.py`) — ouvre sa **propre session** `SessionLocal()` (différente de celle de la requête, car elle s'exécute après la réponse) :

5. **OCR — `process_file()` dans `ocr/stage3_ocr.py`** :
   - Détermine l'extension. Pour un PDF : `extract_native_text(pdf_path)` essaie d'abord `pdfplumber` (`pdf.pages[i].extract_text()` pour chaque page, jointes par `"\n\n"`).
   - Si `len(native) >= MIN_CHARS` (50 caractères) → `extraction_method = "pdfplumber_native"`.
   - Sinon, **fallback Tesseract** : `extract_pdf_with_ocr()` convertit le PDF en images (`pdf2image.convert_from_path(dpi=200)`) puis `pytesseract.image_to_string(page, lang="fra+eng")` page par page, jointes par `"\n\n--- page ---\n\n"` → `extraction_method` devient `"tesseract_pdf"`.
   - Pour une image (`.png/.jpg/.jpeg/.tiff/.tif/.bmp`) : toujours Tesseract direct (`extract_image_with_ocr`) → `"tesseract_image"`.
   - `pytesseract.pytesseract.tesseract_cmd` est codé en dur sur `r"C:\Program Files\Tesseract-OCR\tesseract.exe"`.
   - Retour exact : `{"file", "filename", "doc_type", "source", "file_format", "text", "char_count", "extraction_method", "language_detected", "status"}`. `status` vaut `"ok"`, `"empty"` (texte < `MIN_CHARS`) ou `"skipped"` (format non supporté).
   - `detect_language()` — heuristique simple : >100 caractères arabes (plage Unicode `؀-ۿ`) → `"ar"` ; sinon présence de mots français courants (`le `, `la `, `est `, ...) → `"fr"` ; sinon mots anglais → `"en"` ; sinon `"unknown"`.

6. **Classification par règles — `classify()` dans `ocr/stage4_classify.py`** :
   - Si texte vide ou < 30 caractères → `{"predicted_type": "autre", "predicted_categorie": "unknown", "confidence": "low", "scores": {}}`.
   - Sinon, pour chacun des 17 types dans `RULES`, compte combien de patterns regex matchent dans `text.lower()` : `score = sum(1 for p in patterns if re.search(p, text_lower))`.
   - Le type avec le score le plus élevé est retenu (`best_type = max(scores, key=scores.get)`).
   - `ratio = best_score / n_patterns` (nombre de patterns définis pour ce type).
   - Confiance : `high` si `best_score >= 3` OU `ratio >= 0.4` ; `medium` si `best_score == 2` OU `ratio >= 0.2` ; sinon `low`.
   - `predicted_categorie` vient de `CATEGORIE_MAP` (dict `{doc_type: categorie_groupe}` construit depuis `RULES`).

7. **NER — `extract_entities()` dans `ocr/ner.py`** (appelé seulement à la demande via `GET /documents/{id}/ner`, **pas** dans `process_document` lui-même) :
   - Singleton `get_nlp()` charge `spacy.load("fr_core_news_md")` une seule fois.
   - `preprocess_text()` nettoie le texte (sauts de ligne multiples, séparateurs `────`, numéros de page, tirets isolés) puis `normalize_caps()` met les mots tout en majuscules en Title Case (`"UNIVERSITÉ CADI AYYAD"` → `"Université Cadi Ayyad"`) car spaCy traite mieux le Title Case.
   - `doc = nlp(clean)`, parcourt `doc.ents`, ignore `IGNORED_LABELS` (`CARDINAL, ORDINAL, PERCENT, MONEY, QUANTITY, NORP`), mappe via `LABEL_MAP` (`PER/PERSON→PERSON`, `ORG→ORG`, `LOC/GPE/FAC→LOC`, `DATE/TIME→DATE`, `PRODUCT/EVENT/LAW→MISC`).
   - Découpe chaque entité sur les `\n` internes pour éviter de fusionner un titre de section avec l'entité précédente.
   - Filtre le bruit (`_is_junk`) : chiffres romains seuls, abréviations (`réf, tél, fax, art, page, domaine`), titres de section génériques (`introduction, conclusion, bilan, ...`).
   - Complète avec des regex dédiées : `find_dates()` (formats `jj/mm/aaaa` et `"15 janvier 2024"`), `find_references()` (`N°474/2025`, `Réf. N°123`) — n'ajoute que si pas de chevauchement avec une entité déjà trouvée.
   - **Gazetteer** : `find_known_orgs()` ancre sur les mots-clés `Université|Ministère|Faculté|École|Institut|Académie|Département` et étend le span jusqu'à 3 mots Title-Case suivants (sauf si c'est une ville connue) ; `find_known_locations()` cherche ~100 noms de villes marocaines codés en dur dans `MOROCCAN_CITIES` (grandes villes, région orientale — important pour ENIAD Berkane, villes du Nord/Sud/Centre, quartiers connus). Les correspondances du gazetteer **écrasent** les entités spaCy qui se chevauchent (car spaCy mélabellise souvent ces cas, ex. "Meknès" tagué PERSON).
   - `merge_adjacent()` fusionne deux entités du même label séparées par ≤1 caractère et sans saut de ligne (ex. "Mohamed" + "Alami" → "Mohamed Alami").
   - Déduplication finale par `(text.lower(), label)`.
   - Retour : `{"entities": [...], "counts": {"PERSON":n, "ORG":n, "LOC":n, "DATE":n, "MISC":n}, "total": n, "model": "fr_core_news_md"}`.

8. **Sauvegarde SQLite** — dans `process_document()`, une fois OCR + classification terminés :
   ```python
   analysis = AIAnalysis(
       document_id=doc_id,
       doc_type=clf.get("predicted_type", "autre"),
       categorie=clf.get("predicted_categorie", "autre"),
       confidence=clf.get("confidence", "low"),
       extracted_text=extracted[:5000],      # tronqué à 5000 caractères !
       language=ocr_result.get("language_detected", "fr"),
       char_count=ocr_result.get("char_count", len(extracted)),
       extraction_method=ocr_result.get("extraction_method", ""),
       error=None,
   )
   doc.status = "done"
   db.add(analysis)
   _assign_to_folder(db, doc, analysis.categorie, analysis.doc_type)
   db.commit()
   ```
   `_assign_to_folder()` cherche un `Folder` existant avec ce `(categorie, doc_type)` ; sinon le crée (`auto_created=True`, nom `f"{categorie.capitalize()} / {doc_type.replace('_',' ').capitalize()}"`) ; assigne `doc.folder_id`.

9. **Indexation ChromaDB** — seulement si `extracted.strip()` non vide :
   - `vs_add(doc_id=str(doc_id), text=extracted, metadata={"filename", "doc_type", "language"})` → collection `"documents"`.
   - Puis, dans un `try/except` séparé : `split_into_chunks(extracted)` (`chunking.py`, taille cible 1200 caractères, chevauchement 150, coupe sur limites de phrase/paragraphe si possible) → `add_chunks_batch(ids, chunks, metas)` où chaque `id = f"doc_{doc_id}_chunk_{j}"` et chaque `meta` contient `source="upload"`, `upload_doc_id=str(doc_id)`, `chunk_index`, `total_chunks` → collection `"rag_chunks_e5"`.
   - **Si cette indexation RAG échoue** (ex. téléchargement du modèle e5 qui timeout), l'exception est attrapée et seulement loguée (`log.error`) — le document reste `status="done"` mais n'est jamais indexé pour le chatbot. C'est exactement le bug identifié et corrigé par le pré-chauffage au démarrage (§1, point 2).

10. **Changement de statut** — `doc.status` passe de `"pending"` à `"done"` (ou `"error"` si une exception est levée n'importe où dans le bloc `try`, capturée dans le `except Exception as e` global qui crée une `AIAnalysis` d'erreur `doc_type="unknown"`).

11. **Le frontend poll** — `pollUntilDone(docId, onTick)` dans `api.ts` lance un `setInterval` toutes les **2000 ms**, appelle `fetchDocument(id)` (`GET /documents/{id}`), et `onTick(doc.status)` est appelé à chaque tick. Dès que `status === "Traité"` (mappé depuis `"done"`) ou `"Erreur"` (`"error"`), l'intervalle est nettoyé et la promesse résolue/rejetée. **Aucun timeout maximal n'est implémenté** — le polling continue indéfiniment si le document reste `pending`.

---

## 4. FONCTIONNALITÉS — COMMENT CHAQUE FEATURE MARCHE

### 4.1 Classification par règles (`stage4_classify.py`)

17 types dans 4 groupes (`CATEGORIES`) :
- **Rapports & CR** (`rapports_cr`) : `rapport_activite, rapport_etude, compte_rendu, proces_verbal`.
- **Administratif** (`administratif`) : `note_service_circulaire, decision_administrative, correspondance_officielle, attestation_certificat, contrat_convention, appel_offres, formulaire_demande, facture`.
- **Pédagogique** (`pedagogique`) : `cours_polycope, td_tp, sujet_examen, rapport_pfa_pfe, emploi_du_temps`.
- **Non classifié** : `autre`.

Mécanisme de score : chaque type a une liste de patterns regex (ex. `facture` a 18 patterns dont `r"facture\s*fiscale"`, `r"montant\s*ttc"`, `r"tva\s*\d+\s*%"`, `r"invoice\s*#"`, `r"due\s*date"`). Le score d'un type = nombre de patterns qui matchent au moins une fois dans le texte en minuscules (`re.search`, pas de comptage d'occurrences multiples). Pas de pondération par pattern — chaque pattern compte pour 1 point peu importe son poids "métier" implicite.

Seuils de confiance (rappel exact du code) :
```python
ratio = best_score / n_patterns
if best_score >= 3 or ratio >= 0.4:   confidence = "high"
elif best_score == 2 or ratio >= 0.2: confidence = "medium"
else:                                  confidence = "low"
```

Performance : aucune dépendance lourde (juste `re` du stdlib), donc < 1 ms par document.

### 4.2 Classification ML (`classify_ml.py`)

- `load_dataset()` lit un fichier `.jsonl`, extrait `text` (tronqué à 3000 caractères) et `predicted_type`/`label`/`doc_type` comme étiquette, ignore les textes < 30 caractères.
- `filter_rare_classes()` supprime les classes avec moins de `MIN_DOCS_PER_CLASS = 3` exemples.
- **Pipeline SVM** (`build_svm`) : `TfidfVectorizer(ngram_range=(1,2), max_features=50_000, sublinear_tf=True, min_df=2, strip_accents="unicode")` → `LinearSVC(max_iter=5000, C=1.0)`.
- **Pipeline RandomForest** (`build_rf`) : `TfidfVectorizer(ngram_range=(1,1), max_features=30_000, sublinear_tf=True, min_df=2, strip_accents="unicode")` → `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42)`.
- `train()` : split 80/20 stratifié (si chaque classe a ≥2 membres), entraîne les deux pipelines, retient le meilleur pour le rapport `classification_report`, sauvegarde **les deux modèles** + le `LabelEncoder` en pickle (`backend/models/svm_pipeline.pkl`, `rf_pipeline.pkl`, `label_encoder.pkl`).
- **Inférence (`predict()`)** : `LinearSVC` n'a pas de `predict_proba` natif → `svm.decision_function([text])[0]` puis `_softmax()` maison (`e = np.exp(x - x.max()); e/e.sum()`) pour obtenir des pseudo-probabilités. `RandomForest` a un vrai `predict_proba`. **Ensemble** : `avg_p = 0.55 * svm_p + 0.45 * rf_p` (SVM légèrement favorisé). `pred_idx = argmax(avg_p)`, `label = le.classes_[pred_idx]`.
- Confiance : `high` si `score >= 0.70`, `medium` si `>= 0.45`, sinon `low`.
- `top3` = les 3 classes avec la plus haute probabilité moyenne, triées décroissant.
- `_load_models()` est un singleton process-wide (`_svm_cache, _rf_cache, _le_cache`) — chargé une seule fois, lève `FileNotFoundError` si les `.pkl` n'existent pas (capturée par `get_ml_prediction()` qui retourne alors un `_fallback()` : `predicted_type="autre", confidence="low", model="fallback"`).
- Accuracy mesurée lors de l'entraînement réel sur ce projet (réentraînement avec `facture` ajouté, 18 classes, `MIN_DOCS_PER_CLASS=3`) : **SVM 99,9 %**, **RandomForest 99,6-99,7 %** sur le split test.

### 4.3 NER (`ner.py`)

Voir le détail complet en §3 point 7. Résumé du modèle et de **toutes** les règles de post-traitement appliquées dans l'ordre :
1. Modèle de base : `spacy.load("fr_core_news_md")`.
2. `preprocess_text()` : nettoyage des artefacts OCR + `normalize_caps()` (ALL CAPS → Title Case via `UPPER_WORD_RE` qui cible les mots ≥3 lettres majuscules accentuées).
3. Extraction spaCy avec mapping de labels (`LABEL_MAP`) et filtre `IGNORED_LABELS`.
4. Découpe sur `\n` interne à chaque entité (évite les fusions de titres de section).
5. Filtre `_is_junk` (chiffres romains, abréviations, mots de section génériques).
6. Ajout de dates par regex (`DATE_PATTERNS` + `DATE_PATTERNS_EXTRA`) — formats numériques `jj/mm/aaaa`, dates en lettres, plages d'années `aaaa-aaaa`.
7. Ajout de références par regex (`REF_PATTERNS`) — `N°474/2025`, `Réf. N°123`.
8. **Gazetteer** villes marocaines (`MOROCCAN_CITIES`, liste exhaustive incluant explicitement la région orientale "important pour ENIAD Berkane") et organisations (`ORG_KEYWORD_RE` ancré sur `Université|Ministère|Faculté|École|Institut|Académie|Département`, extension jusqu'à 3 mots) — ces correspondances **remplacent** les entités spaCy qui se chevauchent.
9. `merge_adjacent()` fusionne les entités adjacentes du même label.
10. Déduplication par `(text.lower(), label)`.

Sortie : `{"entities": [{"text","label","start","end"}], "counts": {PERSON,ORG,LOC,DATE,MISC}, "total", "model": "fr_core_news_md"}`.

### 4.4 Résumé automatique (`summarize.py` + `resume_mt5.py`)

`backend/summarize/resume_mt5.py` est le **script de prototypage original** d'Ayoub (non importé en production — il a des effets de bord au niveau module : charge le modèle immédiatement et lit un chemin Linux codé en dur `/home/ayoub/Desktop/PFA/.../dataset.jsonl`). La logique a été **réimplémentée proprement** dans `backend/ocr/summarize.py`.

- Modèle exact : `csebuetnlp/mT5_multilingual_XLSum` (`MT5_MODEL_NAME`).
- `_load_mt5()` est un singleton (`_mt5_tokenizer, _mt5_model, _mt5_device`) — charge une seule fois, choisit `"cuda" if torch.cuda.is_available() else "cpu"`.
- `DOC_TYPE_CONFIG` mappe chaque `doc_type` vers `{"max_new_tokens", "min_new_tokens"}` — ex. `facture: 80/20`, `rapport_activite: 200/60`, `compte_rendu: 150/40`, `formulaire: 60/15`. Type non listé → `DEFAULT_CONFIG = {120, 30}`.
- `build_prompt(text, doc_type)` choisit une instruction dans `DOC_TYPE_PROMPTS` selon le type (ex. pour `facture` : `"Résume cette facture : montant, client, date."`) ; type non listé → `"Résume ce document administratif en français."`. Prompt final : `f"{instruction}\n\nDocument:\n{text}\n\nRésumé:"`.
- `_summarize_mt5()` : tokenize (`max_length=1024`, `truncation=True`), génère avec `model.generate(max_new_tokens=config[...], min_new_tokens=config[...], num_beams=2, repetition_penalty=2.0, length_penalty=1.2, early_stopping=True)`. `num_beams` a été volontairement réduit de 6 (script original d'Ayoub) à **2** pour la latence (sur un GPU modeste, ce changement a réduit le temps de réponse de ~25-36 s à ~5-8 s par appel après chargement du modèle).
- `_apply_max_chars(summary, max_chars)` : si le résumé dépasse `max_chars`, tronque puis cherche le dernier `.` après la moitié de la limite pour couper à une phrase complète ; sinon ajoute `"..."`.
- **Fallback TextRank** (`_summarize_textrank`) — déclenché par n'importe quelle exception dans `_summarize_mt5` (ex. modèle indisponible, OOM) : TF-IDF maison (`compute_tfidf`) + similarité cosinus entre phrases + algorithme TextRank itératif (`damping=0.85`, `iterations=30`, formule PageRank classique) + `position_bonus()` (1.4× pour la première phrase, 1.1× pour les deux dernières, 1.0× sinon) → sélectionne les `n_sentences` phrases au score combiné le plus élevé, remises dans l'ordre original.
- `get_summary()` ne lève jamais d'exception — capture tout et retourne `_empty()` + `"error"` en cas d'échec total.

### 4.5 Recherche sémantique

- Modèle : `ONNXMiniLM_L6_V2` (anglais, intégré à ChromaDB) pour la collection `"documents"` — **384 dimensions** (taille standard MiniLM-L6).
- `vector_store.search_documents(query, n_results)` interroge `_collection.query(query_texts=[query], n_results=n, include=["documents","metadatas","distances"])`, convertit chaque distance en score `1.0 - dist`.
- **Bug du mismatch de doc_id, et son correctif** (`GET /documents/search` dans `routes/documents.py`) : ChromaDB contient des `doc_id` numériques (`"3"`, uploadés, présents en SQLite) ET des `doc_id` du type `"dataset_4582"` (corpus brut, absents de SQLite). L'ancien code faisait `int(hit["doc_id"])` sans vérifier — ce qui levait une exception sur les ids non numériques et retournait systématiquement `[]`. Le code actuel teste `doc_id_str.isdigit()` ; si vrai, cherche en SQLite (`sqlite_doc`) ; si la ligne existe **et** a une analyse, applique `can_access_document()` puis retourne `source: "uploaded"` avec les vraies métadonnées SQLite ; sinon (id non numérique ou absent de SQLite), retourne directement les métadonnées ChromaDB avec `source: "dataset"`, en appliquant le même filtre `PROFESSOR_BLOCKED_TYPES` directement sur `metadata.get("doc_type")` (car il n'y a pas de ligne `Document`/`AIAnalysis` pour ces entrées).
- Champs retournés : `doc_id, filename, doc_type, score, snippet, source`.

### 4.6 Détection de doublons et similaires

- `find_duplicates(doc_id, threshold=0.90)` : récupère le texte du document source dans ChromaDB, interroge les 20 plus proches (`n_results=min(count, 20)`), exclut le document lui-même, garde ceux avec `score >= threshold`, trie décroissant.
- `find_similar(doc_id, n_results=5)` : même requête, sans seuil, garde simplement les `n_results` premiers après exclusion de soi-même.
- Le calcul de similarité cosinus est **interne à ChromaDB** (espace configuré `"hnsw:space": "cosine"` lors de la création de la collection) — `score = 1.0 - distance` où `distance` est la distance cosinus retournée par la requête `query()`.
- `GET /documents/{id}/duplicates` et `GET /documents/{id}/similar` re-résolvent chaque `doc_id` ChromaDB en ligne SQLite (`db.query(Document).filter(Document.id == did).first()`) pour renvoyer `filename`/`doc_type` réels ; ignore silencieusement (`continue`) les ids non convertibles en `int` ou introuvables en SQLite.

### 4.7 RAG Chatbot

Pipeline complet (`POST /chatbot/ask` → `ask_chatbot()` dans `chatbot_routes.py`) :
1. `rag_query(req.question, n_results=req.n_results)` → délègue à `rag_store.query()`.
2. **`query()` dans `rag_store.py` — recherche hybride en 3 passes** :
   - **(1) Phrases nommées** : `_extract_proper_nouns(question)` extrait jusqu'à 3 séquences de mots Title-Case consécutifs (regex `[A-ZÀ-Ý][a-zà-ÿ'-]+(?:\s+[A-ZÀ-Ý][a-zà-ÿ'-]+)+`, ex. "Loubna Naciri"). Pour chacune, requête ChromaDB avec `where_document={"$contains": phrase}` (filtre substring exact) limitée à `EXACT_MATCH_POOL=20` candidats, puis ajoute un **bonus de propriété** (`_ownership_boost`, +0.20) si la phrase apparaît juste après un marqueur sujet (`étudiant, élève, délivré à, atteste que, certifie que, concernant`) — désambiguïse le cas où le même nom apparaît comme signataire ailleurs. Garde le top `EXACT_MATCH_TOP=8` par phrase.
   - **(2) Documents utilisateur** (`_user_docs_search`) : recherche **brute-force** (produit scalaire numpy) sur tous les chunks dont `metadata.source in ["upload","manual"]`, contournant le délai de compaction HNSW de ChromaDB (un document juste indexé n'est pas immédiatement cherchable via `query()` vectoriel classique, mais l'est via `get()` qui scanne les métadonnées) — garantit que "uploader puis poser une question dessus" fonctionne immédiatement.
   - **(3) Recherche vectorielle dense classique** sur tout le corpus, top `n_results`.
   - Fusion : dédoublonnage par `chunk_id` en gardant le score le plus élevé, tri décroissant, retourne `merged[:n_results + EXACT_MATCH_TOP]`.
3. Si aucun hit → réponse statique `"Aucun document pertinent n'a été trouvé..."`, `sources=[]`.
4. `_build_context(hits)` formate chaque chunk en `f"[Source: {filename}]\n{text}"`, joint par `"\n\n---\n\n"`.
5. Appel Groq : `client.chat.completions.create(model=GROQ_MODEL, messages=[{"role":"system", "content": SYSTEM_PROMPT}, {"role":"user", "content": f"Contexte:\n\n{context}\n\nQuestion: {req.question}"}])`. `GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")`. **Une retry automatique** (boucle `for attempt in range(2)`) en cas d'échec transitoire de l'appel Groq, avant de lever `502`.
6. `SYSTEM_PROMPT` impose : répondre uniquement à partir du contexte, dire clairement si la réponse n'y est pas, toujours citer le(s) fichier(s) source.
7. **`_dedupe_sources(hits, answer)`** : regroupe les hits par `filename` en gardant le score max par fichier ; puis, **si le texte de la réponse cite explicitement certains noms de fichiers**, ne garde que ceux-là (`cited = [s for filename,s in best.items() if filename in answer]`) — sinon retourne tous les candidats. Trié par score décroissant.

### 4.8 Authentification et contrôle d'accès

- **Deux utilisateurs codés en dur** dans `routes/auth.py` :
  - `admin@eniad.ma` / mot de passe `admin2026` / rôle `admin`.
  - `prof@eniad.ma` / mot de passe `prof2026` / rôle `professor`.
- `POST /auth/login` vérifie `email + password + role` exact contre `DEMO_USERS`, sinon `401`.
- **Token** = `base64.b64encode(json.dumps({"email": ..., "role": ...}).encode()).decode()` — **pas de JWT, pas de signature, pas d'expiration**. Décodable et falsifiable trivialement côté client (suffisant pour une démo PFA, explicitement documenté comme tel dans le docstring du fichier).
- Côté `routes/documents.py`, `get_current_user_role(request)` lit l'en-tête `Authorization: Bearer <token>`, décode le base64+JSON, retourne `role` si c'est `admin` ou `professor`, sinon (ou si absent/invalide) **défaut à `professor`** (accès restreint par défaut, fail-safe).
- `PROFESSOR_BLOCKED_TYPES` (rappel) : `decision_administrative, contrat_convention, appel_offres, formulaire_demande, note_service_circulaire, correspondance_officielle, attestation_certificat, facture`.
- `can_access_document(doc, role)` : `admin` → toujours `True` ; document sans analyse encore → visible par tous ; sinon `doc.analysis.doc_type not in PROFESSOR_BLOCKED_TYPES`.
- **Où le contrôle s'applique** dans `routes/documents.py` :
  - `GET /documents/` — filtre la liste après requête SQL (`[d for d in docs if can_access_document(d, role)]`).
  - `GET /documents/{id}` — `403 "Accès refusé — document administratif réservé aux administrateurs"` si bloqué.
  - `GET /documents/stats` — stats calculées uniquement sur les documents accessibles.
  - `GET /documents/search` — filtre les deux types de résultats (uploadés via `can_access_document`, dataset via comparaison directe de `doc_type`).
- Côté frontend, double protection (cosmétique, la vraie sécurité est serveur) : `DocumentsList.tsx` redéfinit `PROFESSOR_BLOCKED_TYPES` en dur et filtre côté client ; `Upload.tsx` affiche une modale "Accès refusé" si l'API renvoie `403` (`err.status === 403` détecté dans `fetchDocument()` de `api.ts`).

### 4.9 Auto-organisation des dossiers

**Note de divergence avec un éventuel cahier des charges antérieur** : il n'existe pas de modèles `DocumentFolder`/`DocumentFolderAssignment` distincts. Le projet réutilise le modèle `Folder` déjà existant (table `folders`, avec colonnes ajoutées `categorie`, `doc_type`, `auto_created`) et le champ `Document.folder_id` — pas de table de jointure séparée.

- `_build_organization_plan(db)` (`routes/documents.py`) : requête tous les `Document` avec `status == "done"` (jointure implicite via `.join(AIAnalysis)`), groupe par tuple `(categorie, doc_type)` dans un dict Python, construit un `FolderGroupOut` par groupe (nom = `f"{categorie.capitalize()} / {doc_type.replace('_',' ').capitalize()}"`), trie par taille décroissante. Calcule aussi `dominant_categorie`/`dominant_percent` (catégorie la plus fréquente / son pourcentage du total).
- `POST /documents/auto-organize` et `GET /documents/organization` retournent **le même plan**, calculé à la volée, **sans rien persister**.
- `POST /documents/auto-organize/apply` : pour chaque groupe du plan, cherche un `Folder` existant `(categorie, doc_type)` ; sinon le crée (`auto_created=True`) ; puis pour chaque document du groupe, met à jour `doc.folder_id` s'il diffère. Retourne `{success, folders_created, documents_assigned}`.
- `_assign_to_folder()` (utilisée aussi automatiquement à chaque (ré)classification, voir §3 point 8) fait exactement la même logique find-or-create, donc l'organisation se met aussi à jour **sans appel manuel** dès qu'un document est classifié.
- `GET /documents/folders` retourne uniquement les `Folder` avec `auto_created == True`, chacun avec ses documents assignés.

---

## 5. FRONTEND — COMMENT CHAQUE PAGE MARCHE

### 5.1 `Login.tsx`

- Champs : email (`type="email"`), mot de passe (avec bouton afficher/masquer, icônes `Eye`/`EyeOff`), sélecteur de rôle (boutons `Administrateur`/`Professeur`, état `role` initialisé à `"professor"`), case "Se souvenir de moi".
- `handleSubmit` appelle `login(email, password, role)` de `api.ts` → `POST /api/auth/login`.
- Si `remember` est cochée → `localStorage.setItem("doc_session", email)` + `localStorage.setItem("auth_user", JSON.stringify(user))` ; sinon `sessionStorage` (mêmes clés).
- `onLogin(email)` est appelé pour faire remonter l'état d'authentification à `App.tsx`.
- Le badge de rôle n'est **pas** affiché dans `Login.tsx` lui-même — il apparaît dans le header de `App.tsx` après connexion (`AppShell`), lu via `getCurrentUser()?.role` (`api.ts`, qui relit `localStorage`/`sessionStorage`).

### 5.2 `Dashboard.tsx`

- Aucun appel API direct au montage dans ce composant — les `documents` sont passés en props depuis `App.tsx` (qui les a chargés via `apiFetchDocuments()` dans son propre `useEffect`).
- **KPI cards** : calculées en JS pur depuis le tableau `documents` (`totalDocs`, `processedDocs` = `status === "Traité"`, `pendingDocs` = `"En cours" || "En révision"`, `errorDocs` = `"Erreur"`), affichées via `<NumberFlow>` (animation de comptage) sauf en `isLoading` (squelette shimmer).
- **Donut SVG** : `categoriesMap` compte les documents par `doc.category`, `categoryData` calcule les pourcentages, `segments` calcule `strokeDash`/`strokeOffset` cumulatifs pour dessiner chaque tranche en `<circle>` SVG (`viewBox="0 0 42 42"`, rayon `15.915`, technique classique de donut chart en SVG par `stroke-dasharray`). Couleurs via `getColor()` (table `COLOR_MAP` fixe + fallback cyclique `FALLBACK_COLORS`).
- **Activité récente** : `documents.slice(0, 5)` — les 5 documents les plus récents (déjà triés par date côté backend dans `GET /documents/`), badge de statut coloré + pulsation `boxShadow` animée si `status === "Traité"`.
- Le banner "Aperçu AI Intelligent" **n'est pas dans `Dashboard.tsx`** — il est implémenté dans `DocumentsList.tsx` (voir §5.4). `Dashboard.tsx` affiche seulement, pour le rôle `professor`, le texte `"Statistiques filtrées selon votre rôle"`.

### 5.3 `Upload.tsx`

- **Drag & drop** : `handleDragOver`/`handleDragLeave`/`handleDrop` sur un `motion.div`, état `isDragging` change la bordure/fond animés (`framer-motion`/`motion` `animate` prop), `dropFlash` (700 ms) affiche un flash vert au drop réussi.
- **Étapes de progression** : `analysisProgress` typé `"idle"|"upload"|"ocr"|"classification"|"done"`, une barre de progression (`motion.div` avec `width` animée) et 4 cercles d'étape (`Upload/OCR/Classification/Terminé`) dont le remplissage et le `scale` pulsent (`animate={{scale:[0.7,1.15,1]}}`) quand l'étape est atteinte.
- **Polling** : `pollUntilDone(docId, onTick)` toutes les 2000 ms (voir §3 point 11) — `onTick` met à jour `analysisProgress` à `"classification"` dès que le statut devient `"En cours"`.
- **Résultat** : une fois `done`, `fetchNER(docId)` est tenté en complément (optionnel, capturé silencieusement en cas d'échec) avant d'afficher le panneau résultat (catégorie, type, barre de confiance, texte OCR extrait).
- **Gestion 403** : si `err.status === 403` (document classé dans un type bloqué pour le rôle courant), affiche une **modale dédiée** "Accès refusé" plutôt que la bannière d'erreur générique.

### 5.4 `DocumentsList.tsx`

- `documents` reçus en props (déjà filtrés côté serveur selon le rôle par `GET /documents/`). **Filtre client redondant** : `PROFESSOR_BLOCKED_TYPES` redéfini en dur, appliqué dans `filteredDocuments` (`useMemo`) si `role === "professor"`.
- **Recherche sémantique** : `handleSemanticInput` débounce à **400 ms** (`setTimeout` dans un `useRef`), appelle `searchDocuments(value, 10)` → `GET /documents/search?q=...&limit=10`. Pendant que `semanticResults !== null`, le tableau normal est **remplacé** par un panneau de résultats sémantiques distinct (score, extrait, type) ; `clearSemanticSearch()` revient au tableau normal.
- **Indicateur de rôle** : pour `admin`, un cadenas `🔒` apparaît à côté du nom de fichier si `PROFESSOR_BLOCKED_TYPES.has(doc.documentType)` (signale visuellement les documents normalement masqués aux professeurs) ; pour `professor`, une bannière jaune fixe rappelle que certains types sont masqués.
- **Bannière "Aperçu AI Intelligent"** : chargée au montage (`useEffect`) via `getOrganizationPlan()` (`POST /documents/auto-organize`) et `getFolders()`. Affichée si `orgPlan.total_documents > 0` et non explicitement masquée (`bannerDismissed`). Si des dossiers existent déjà (`alreadyOrganized`), affiche un lien "Documents organisés — Voir les dossiers" ; sinon propose "Voir le plan d'organisation" (ouvre une modale listant les groupes prévus) avec un bouton "Appliquer l'organisation" qui appelle `applyOrganization()` et affiche un toast de confirmation.

### 5.5 `DocumentDetail.tsx`

6 onglets (`TabType`), tous gérés par le même composant, chacun avec son propre chargement à la demande :

1. **`text`** — affiche `doc.extractedText` tel quel, aucun appel réseau (donnée déjà présente dans l'objet `doc`).
2. **`ner`** — au montage du composant (pas seulement à l'activation de l'onglet), si `doc.entities` est vide et `doc.status === "Traité"`, appelle `fetchNER(doc.id)` (chargement **anticipé**, pas paresseux comme les autres onglets). Affiche un texte surligné par regex construite dynamiquement à partir des entités (triées par longueur décroissante pour matcher les sous-chaînes les plus longues en premier), plus des listes par catégorie (Personnes/Organisations/Lieux/Dates) avec animation d'apparition échelonnée.
3. **`json`** — vue JSON brute, aucun appel réseau (`JSON.stringify` de l'objet `doc` simplifié).
4. **`similar`** — chargement **paresseux, une seule fois par document** (`similarFetched` flag) : au premier passage sur cet onglet, `Promise.all([findDuplicates(docId, 0.90), findSimilar(docId, 5)])` → deux sections distinctes : "Doublons détectés (similarité ≥ 90%)" et "Documents similaires (top 5)", chacune avec un badge coloré selon le pourcentage (vert ≥95%, ambre ≥85%, rouge sinon).
5. **`summary`** — slider "Nombre de phrases" (1-10), toggle "Limiter la longueur" + input numérique (100-2000, pas de 50) si activé. Tout changement (`summarySlider`, `maxCharsEnabled`, `maxChars`) redéclenche `fetchSummary(docId, sentences, maxChars)` (`GET /documents/{id}/summarize`). Affiche le résumé, des badges (phrases utilisées, type de document, taux de compression, méthode `mT5_multilingual_XLSum`/`TextRank+TF-IDF`, et un badge "✂ N car." si une troncature a été appliquée), plus les mots-clés.
6. **`ml`** — chargement paresseux une fois (`mlFetched`) : `fetchMLClassification(docId)` (`GET /documents/{id}/classify-ml`). Affiche une **comparaison côte à côte** : type prédit par les règles (`keyword_type`, "< 1ms") vs type prédit par ML (`ml_type`, "99.9%"), un message "✓ Les deux modèles sont d'accord" ou "⚠ Résultats différents" selon `agreement`, une barre de confiance ML colorée, et le détail des 3 meilleures prédictions (`top3`) avec barres animées.

### 5.6 `ChatWidget.tsx`

- **Bouton flottant** : `68×68px` (`h-[68px] w-[68px]`), position `fixed bottom-6 right-6` (24px des bords), `z-[1000]`, fond `#4f46e5` (hover `#3525cd`), ombre `shadow-[0_6px_16px_rgba(79,70,229,0.45)]`.
- **Animation shake** : déclenchée à **5000 ms, 10000 ms et 15000 ms** après le montage (3 `setTimeout` dans un `useEffect`), uniquement si `!hasInteracted`. Chaque shake dure 600 ms (classe CSS `.shaking`, keyframes de rotation `0°→-15°→15°→-10°→10°→-5°→5°→0°`).
- **Pulse ring** : animation CSS continue (`::before`, `pulse-ring 2s ease-out infinite`, scale 1→1.5 + opacité 0.6→0) tant que `!hasInteracted` ; s'arrête définitivement (`animation: none`) dès le premier clic (`handleButtonClick` met `hasInteracted=true`).
- **Panneau de chat** : `380×520px`, position `bottom-[92px] right-6`, plein écran sur mobile (`max-sm:inset-0 ... max-sm:w-screen max-sm:h-screen`). Animation d'ouverture : `motion.div` avec transition `{type: "spring", stiffness: 400, damping: 30}`, `initial/exit={{opacity:0, y:20, scale:0.95}}`.
- **Messages** : bulles utilisateur alignées à droite (`bg-[#4f46e5] text-white`), assistant à gauche (`bg-[#f3f4f6]`), glissement directionnel à l'entrée (`initial={{x: role==="user"?24:-24}}`). Les sources citées s'affichent en petites puces sous le message assistant.
- **Indicateur de frappe** : remplace l'ancien spinner — 3 points (`motion.span`) animant `opacity:[0.3,1,0.3]` et `scale:[0.8,1,0.8]` en boucle infinie avec un délai échelonné de 0.2 s entre chaque point.
- `askChatbot(question)` (`api.ts`) → `POST /api/chatbot/ask`, réponse affichée comme nouveau message `assistant` avec ses `sources`.

---

## 6. ROUTES API — LISTE COMPLÈTE

### `backend/routes/documents.py` (prefix `/documents`)

| Méthode & Path | Description | Paramètres | Réponse |
|---|---|---|---|
| `POST /upload` | Upload + déclenche le traitement de fond | body: `multipart/form-data` (`file`) | `202` `UploadResponse{message, document_id, status:"pending"}` |
| `GET /stats` | Statistiques globales, filtrées par rôle | — | `StatsOut{total, done, pending, error, by_type}` |
| `GET /search` | Recherche sémantique ChromaDB, filtrée par rôle | `q` (requis), `limit` (déf. 5, 1-20) | `list[dict]{doc_id, filename, doc_type, score, snippet, source}` |
| `GET /` | Liste des documents, filtrée par rôle | `skip`, `limit` (déf. 50), `status` | `list[DocumentOut]` |
| `POST /auto-organize` | Calcule le plan d'organisation (sans rien créer) | — | `OrganizationPlanOut` |
| `GET /organization` | Même plan, calculé à la volée | — | `OrganizationPlanOut` |
| `POST /auto-organize/apply` | Crée/assigne les dossiers réellement | — | `ApplyOrganizationOut{success, folders_created, documents_assigned}` |
| `GET /folders` | Dossiers auto-créés + leurs documents | — | `list[FolderGroupOut]` |
| `GET /taxonomy` | Les 17 types reconnus + leur catégorie | — | `list[TaxonomyTypeOut]` |
| `GET /{doc_id}` | Détail d'un document (403 si bloqué par rôle) | — | `DocumentOut` |
| `POST /{doc_id}/reclassify` | Réexécute `classify()` sur le texte déjà extrait | — | `DocumentOut` |
| `GET /{doc_id}/ner` | Extraction NER à la demande | — | `NEROut{doc_id, filename, doc_type, entities, counts, total, model}` |
| `GET /{doc_id}/classify-ml` | Classification ML + comparaison avec les règles | — | `dict{doc_id, filename, keyword_type, ml_type, ml_confidence, ml_score, model, top3, agreement}` |
| `GET /{doc_id}/summarize` | Résumé automatique | `sentences` (déf. 3), `max_chars` (optionnel) | `SummaryResult` |
| `GET /{doc_id}/duplicates` | Doublons détectés | `threshold` (déf. 0.90) | `list[DuplicateResult]` |
| `GET /{doc_id}/similar` | Top-N documents similaires | `limit` (déf. 5, 1-20) | `list[DuplicateResult]` |
| `DELETE /{doc_id}` | Supprime de SQLite + ChromaDB (deux collections) | — | `204` |

### `backend/routes/auth.py` (prefix `/auth`)

| Méthode & Path | Description | Body | Réponse |
|---|---|---|---|
| `POST /login` | Authentifie un des 2 comptes démo | `{email, password, role}` | `LoginResponse{token, role, email}` ou `401` |

### `backend/RAG_Chatbot/chatbot_routes.py` (prefix `/chatbot`)

| Méthode & Path | Description | Body | Réponse |
|---|---|---|---|
| `POST /ask` | Pose une question au chatbot RAG | `{question, n_results: 5}` | `ChatResponse{answer, sources: [{filename, doc_type, score}]}` |

---

## 7. DONNÉES DE TEST CONNUES

D'après les éléments observés dans le code et les sessions de test antérieures sur ce projet :

- **Dataset d'entraînement classifieur ML** : après ajout de la classe `facture` (699 documents générés), le dataset comptait **13 708 documents, 18 classes** (17 + `autre`), avec `MIN_DOCS_PER_CLASS = 3`.
- **Accuracy mesurée à l'entraînement** : **SVM (LinearSVC) ≈ 99,9 %**, **RandomForest ≈ 99,6-99,7 %** sur le split test (20 %).
- **ChromaDB** : la collection `"rag_chunks_e5"` a dépassé les 12 000 chunks indexés au fil des sessions de test (corpus de base + uploads). La collection `"documents"` suit une dynamique similaire, alimentée à la fois par le corpus de base (`scripts/index_dataset.py`, ids `dataset_*`) et par les uploads réels (ids numériques).
- **Test end-to-end RAG validé** : upload d'un document (`StudentCharte.pdf` notamment, utilisé comme cas de test répété), vérification qu'il devient immédiatement interrogeable par le chatbot (`_user_docs_search` bypass la latence de compaction HNSW), puis vérification de sa suppression effective des deux collections ChromaDB après `DELETE /documents/{id}` (le pipeline complet : upload → OCR → classification → SQLite → collection `"documents"` → chunks dans `"rag_chunks_e5"` → suppression synchronisée a été testé et confirmé fonctionnel de bout en bout).
- **17 catégories de documents** (taxonomie complète, exposée par `GET /documents/taxonomy`) :

| `doc_type` | `categorie` |
|---|---|
| `rapport_activite` | `rapports_cr` |
| `rapport_etude` | `rapports_cr` |
| `compte_rendu` | `rapports_cr` |
| `proces_verbal` | `rapports_cr` |
| `note_service_circulaire` | `administratif` |
| `decision_administrative` | `administratif` |
| `correspondance_officielle` | `administratif` |
| `attestation_certificat` | `administratif` |
| `contrat_convention` | `administratif` |
| `appel_offres` | `administratif` |
| `formulaire_demande` | `administratif` |
| `facture` | `administratif` |
| `cours_polycope` | `pedagogique` |
| `td_tp` | `pedagogique` |
| `sujet_examen` | `pedagogique` |
| `rapport_pfa_pfe` | `pedagogique` |
| `emploi_du_temps` | `pedagogique` |

(+ `autre` comme 18ᵉ catégorie de repli, hors `RULES`/`CATEGORIE_MAP`.)

---

*Document généré à partir d'une lecture exhaustive du code source actuel — chaque affirmation technique ci-dessus correspond à un fichier, une fonction ou une constante effectivement présente dans le projet au moment de la rédaction.*
