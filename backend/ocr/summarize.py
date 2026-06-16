"""
backend/ocr/summarize.py — Résumé automatique extractif
Approche : TextRank + TF-IDF (zero dependance lourde, zero GPU)

Pourquoi extractif et pas mT5 ?
  - mT5 necessite torch + torchvision compatibles (conflits frequents)
  - TextRank donne d excellents resultats sur texte administratif FR
  - Latence < 100ms vs 10-30s pour mT5
  - Parfait pour demo PFA

Usage CLI (depuis backend/):
  python ocr/summarize.py --text "Texte long..."
  python ocr/summarize.py --file mon_doc.txt
  python ocr/summarize.py --file mon_doc.txt --sentences 5
"""

import re
import math
import argparse
from collections import Counter
from typing import Optional


# ─── Stopwords français ────────────────────────────────────────

STOPWORDS_FR = {
    "le","la","les","un","une","des","du","de","d","l","au","aux",
    "ce","cet","cette","ces","mon","ma","mes","ton","ta","tes","son",
    "sa","ses","notre","nos","votre","vos","leur","leurs",
    "je","tu","il","elle","nous","vous","ils","elles","on",
    "me","te","se","lui","y","en","que","qui","quoi","dont","ou",
    "et","mais","ou","donc","or","ni","car","si","est","sont",
    "a","à","au","par","pour","sur","sous","dans","entre","avec",
    "sans","avant","apres","après","pendant","depuis","jusqu","vers",
    "ici","là","plus","moins","très","bien","aussi","encore","toujours",
    "jamais","souvent","parfois","peut","être","avoir","faire","dit",
    "fait","été","ainsi","dont","comme","tout","tous","toute","toutes",
    "autre","autres","même","mêmes","tel","tels","telle","telles",
    "selon","afin","lors","dès","dès","cela","celui","celle","ceux",
    "celle","lorsque","lorsqu","quand","alors","ensuite","enfin",
    "notamment","notamment","cependant","toutefois","néanmoins",
    "article","alinéa","paragraphe","objet","sujet","ci","dessus",
    "ci-dessus","ci-dessous","ledit","ladite","lesdits","lesdites",
    "susmentionné","présent","présente","présents","présentes",
}


# ─── Preprocessing ────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Nettoie le texte OCR avant résumé."""
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[-=_]{4,}', ' ', text)
    text = re.sub(r'(?i)(page\s*\d+\s*/\s*\d+|-\s*\d+\s*-)', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Découpe le texte en phrases."""
    # Découpe sur . ! ? suivi d'espace+majuscule, ou sur \n\n
    pattern = r'(?<=[.!?])\s+(?=[A-ZÁÀÂÉÈÊËÎÏÔÙÛÜ])|(?<=\n)\n+'
    sentences = re.split(pattern, text)
    # Nettoyer et filtrer
    result = []
    for s in sentences:
        s = s.strip()
        words = s.split()
        if len(words) >= 6:   # phrase trop courte → ignorée
            result.append(s)
    return result


def tokenize(sentence: str) -> list[str]:
    """Tokenise et supprime stopwords."""
    words = re.findall(r'\b[a-zA-ZÀ-ÿ]{3,}\b', sentence.lower())
    return [w for w in words if w not in STOPWORDS_FR]


# ─── TF-IDF maison ────────────────────────────────────────────

def compute_tfidf(sentences: list[str]) -> list[dict]:
    """Calcule TF-IDF pour chaque phrase."""
    tokenized = [tokenize(s) for s in sentences]
    N = len(sentences)

    # IDF
    df = Counter()
    for tokens in tokenized:
        for w in set(tokens):
            df[w] += 1
    idf = {w: math.log((N + 1) / (c + 1)) + 1 for w, c in df.items()}

    # TF-IDF vecteurs
    vectors = []
    for tokens in tokenized:
        if not tokens:
            vectors.append({})
            continue
        tf = Counter(tokens)
        total = len(tokens)
        vec = {w: (cnt / total) * idf.get(w, 1) for w, cnt in tf.items()}
        vectors.append(vec)

    return vectors


def cosine_similarity(v1: dict, v2: dict) -> float:
    """Similarité cosinus entre deux vecteurs TF-IDF."""
    if not v1 or not v2:
        return 0.0
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot     = sum(v1[w] * v2[w] for w in common)
    norm1   = math.sqrt(sum(x**2 for x in v1.values()))
    norm2   = math.sqrt(sum(x**2 for x in v2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


# ─── TextRank ─────────────────────────────────────────────────

def textrank(sentences: list[str], damping: float = 0.85,
             iterations: int = 30) -> list[float]:
    """
    Implémentation TextRank basée sur similarité TF-IDF entre phrases.
    Retourne un score par phrase.
    """
    n = len(sentences)
    if n == 0:
        return []
    if n == 1:
        return [1.0]

    vectors = compute_tfidf(sentences)

    # Matrice de similarité
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = cosine_similarity(vectors[i], vectors[j])

    # Normaliser chaque ligne
    for i in range(n):
        row_sum = sum(sim[i])
        if row_sum > 0:
            sim[i] = [x / row_sum for x in sim[i]]

    # PageRank iteratif
    scores = [1.0 / n] * n
    for _ in range(iterations):
        new_scores = []
        for i in range(n):
            rank = (1 - damping) / n
            rank += damping * sum(sim[j][i] * scores[j] for j in range(n))
            new_scores.append(rank)
        scores = new_scores

    return scores


# ─── Position bonus ───────────────────────────────────────────

def position_bonus(idx: int, total: int) -> float:
    """
    Bonus de position : les premières et dernières phrases
    d'un doc administratif sont souvent importantes.
    """
    if total <= 1:
        return 1.0
    # Première phrase → bonus max
    if idx == 0:
        return 1.4
    # Dernières phrases → léger bonus
    if idx >= total - 2:
        return 1.1
    # Phrases du milieu → neutre
    return 1.0


# ─── Fonction principale ───────────────────────────────────────

def summarize(
    text: str,
    n_sentences: int = 3,
    max_chars: Optional[int] = None,
) -> dict:
    """
    Génère un résumé extractif du texte.

    Args:
        text:        texte brut (issu OCR)
        n_sentences: nombre de phrases dans le résumé (défaut 3)
        max_chars:   tronquer le résumé à max_chars caractères

    Returns:
        {
            "summary":          "Résumé en 3 phrases...",
            "sentences_used":   3,
            "total_sentences":  24,
            "compression_rate": "12.5%",
            "method":           "TextRank+TF-IDF",
            "keywords":         ["éducation", "formation", "ENIAD", ...]
        }
    """
    if not text or not text.strip():
        return _empty()

    text = clean_text(text[:20_000])   # limite à 20k chars
    sentences = split_sentences(text)

    if not sentences:
        return _empty()

    # Si le texte est déjà court → retourner tel quel
    if len(sentences) <= n_sentences:
        return {
            "summary":          text[:max_chars] if max_chars else text,
            "sentences_used":   len(sentences),
            "total_sentences":  len(sentences),
            "compression_rate": "100%",
            "method":           "TextRank+TF-IDF",
            "keywords":         extract_keywords(text),
        }

    # TextRank scores
    scores = textrank(sentences)

    # Score final = TextRank * position_bonus
    final_scores = [
        scores[i] * position_bonus(i, len(sentences))
        for i in range(len(sentences))
    ]

    # Sélectionner les n_sentences meilleures phrases
    ranked_idx = sorted(range(len(sentences)), key=lambda i: final_scores[i], reverse=True)
    selected   = sorted(ranked_idx[:n_sentences])   # remettre dans l'ordre original

    summary = " ".join(sentences[i] for i in selected)

    if max_chars:
        summary = summary[:max_chars]

    orig_len    = len(text)
    summary_len = len(summary)
    compression = f"{(summary_len / orig_len * 100):.1f}%" if orig_len > 0 else "0%"

    return {
        "summary":          summary,
        "sentences_used":   len(selected),
        "total_sentences":  len(sentences),
        "compression_rate": compression,
        "method":           "TextRank+TF-IDF",
        "keywords":         extract_keywords(text),
    }


def _empty() -> dict:
    return {
        "summary":          "",
        "sentences_used":   0,
        "total_sentences":  0,
        "compression_rate": "0%",
        "method":           "TextRank+TF-IDF",
        "keywords":         [],
    }


# ─── Extraction mots-clés ──────────────────────────────────────

def extract_keywords(text: str, top_k: int = 8) -> list[str]:
    """
    Extrait les mots-clés par TF-IDF sur le document entier.
    Retourne les top_k mots les plus significatifs.
    """
    words = re.findall(r'\b[a-zA-ZÀ-ÿ]{4,}\b', text.lower())
    words = [w for w in words if w not in STOPWORDS_FR]
    if not words:
        return []
    counts = Counter(words)
    total  = len(words)
    # Score simple : fréquence relative
    scored = [(w, cnt / total) for w, cnt in counts.most_common(30)]
    # Bonus pour mots capitalisés dans le texte original (noms propres)
    caps   = set(re.findall(r'\b[A-ZÁÀÂÉÈÊËÎÏÔÙÛÜ][a-záàâéèêëîïôùûü]{3,}\b', text))
    caps_lower = {c.lower() for c in caps}
    boosted = [(w, sc * (1.5 if w in caps_lower else 1.0)) for w, sc in scored]
    boosted.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in boosted[:top_k]]


# ─── Wrapper FastAPI ──────────────────────────────────────────

def get_summary(text: str, n_sentences: int = 3) -> dict:
    """
    Appelé depuis routes/documents.py
    Ne lève jamais d'exception.
    """
    try:
        return summarize(text, n_sentences=n_sentences)
    except Exception as e:
        return {**_empty(), "error": str(e)}


# ─── CLI ──────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Résumé automatique extractif — PFA ENIAD")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--text", type=str,  help="Texte à résumer")
    grp.add_argument("--file", type=str,  help="Fichier texte à résumer")
    p.add_argument("--sentences", type=int, default=3, help="Nombre de phrases (défaut 3)")
    p.add_argument("--keywords",  action="store_true",  help="Afficher les mots-clés")
    args = p.parse_args()

    text = open(args.file, encoding="utf-8").read() if args.file else args.text
    result = summarize(text, n_sentences=args.sentences)

    print(f"\n{'='*60}")
    print(f"  RÉSUMÉ AUTOMATIQUE — TextRank + TF-IDF")
    print(f"{'='*60}")
    print(f"\n{result['summary']}\n")
    print(f"  Phrases : {result['sentences_used']} / {result['total_sentences']}")
    print(f"  Taux de compression : {result['compression_rate']}")

    if args.keywords or True:
        print(f"\n  Mots-clés : {', '.join(result['keywords'])}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()