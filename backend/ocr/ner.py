"""
ocr/ner.py — Named Entity Recognition pour documents marocains FR
Pipeline : texte brut → spaCy fr_core_news_md → entités nommées structurées

Labels retournés :
  PERSON → Personnes (noms propres)
  ORG    → Organisations (ministères, écoles, entreprises)
  LOC    → Lieux (villes, régions, pays)
  DATE   → Dates et expressions temporelles
  MISC   → Divers

Usage standalone :
  python ner.py --text "Le directeur Mohamed Alami de l'ENIAD Berkane..."
  python ner.py --file mon_document.txt --json
"""

import re
import argparse

# ─── Singleton modèle spaCy ───────────────────────────────────────────────────

_nlp = None  # chargé une seule fois au premier appel


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("fr_core_news_md")
        except OSError:
            raise RuntimeError(
                "Modèle spaCy 'fr_core_news_md' introuvable.\n"
                "Installez-le : python -m spacy download fr_core_news_md"
            )
    return _nlp


# ─── Mapping labels spaCy → labels normalisés ─────────────────────────────────

LABEL_MAP = {
    "PER":     "PERSON",
    "PERSON":  "PERSON",
    "ORG":     "ORG",
    "LOC":     "LOC",
    "GPE":     "LOC",
    "FAC":     "LOC",
    "DATE":    "DATE",
    "TIME":    "DATE",
    "MISC":    "MISC",
    "PRODUCT": "MISC",
    "EVENT":   "MISC",
    "LAW":     "MISC",
}

IGNORED_LABELS = {"CARDINAL", "ORDINAL", "PERCENT", "MONEY", "QUANTITY", "NORP"}


# ─── Nettoyage texte OCR ───────────────────────────────────────────────────────

def preprocess_text(text: str, max_chars: int = 50_000) -> str:
    text = re.sub(r'\n{3,}',   '\n\n', text)   # sauts de ligne multiples
    text = re.sub(r'[-=_]{4,}', '',    text)   # séparateurs ────
    text = re.sub(r'(?i)(page\s*\d+\s*/\s*\d+|-\s*\d+\s*-)', '', text)
    text = re.sub(r'[ \t]{2,}', ' ',   text)
    return text[:max_chars].strip()


# ─── Fusion entités adjacentes ─────────────────────────────────────────────────

def merge_adjacent(entities: list[dict]) -> list[dict]:
    """
    "Mohamed" (PERSON) + "Alami" (PERSON) → "Mohamed Alami" (PERSON)
    """
    if not entities:
        return []
    merged = [entities[0].copy()]
    for ent in entities[1:]:
        prev = merged[-1]
        if ent["label"] == prev["label"] and ent["start"] - prev["end"] <= 1:
            prev["text"] = prev["text"] + " " + ent["text"]
            prev["end"]  = ent["end"]
        else:
            merged.append(ent.copy())
    return merged


# ─── Fonction principale ───────────────────────────────────────────────────────

def extract_entities(text: str) -> dict:
    """
    Extrait les entités nommées d'un texte français.

    Returns:
        {
            "entities": [{"text": ..., "label": ..., "start": ..., "end": ...}],
            "counts":   {"PERSON": 2, "ORG": 1, "LOC": 1, "DATE": 3, "MISC": 0},
            "total":    7,
            "model":    "fr_core_news_md"
        }
    """
    if not text or not text.strip():
        return _empty()

    nlp   = get_nlp()
    clean = preprocess_text(text)
    doc   = nlp(clean)

    raw = []
    for ent in doc.ents:
        if ent.label_ in IGNORED_LABELS:
            continue
        label = LABEL_MAP.get(ent.label_)
        if label is None:
            continue
        t = ent.text.strip()
        if len(t) < 2 or t.isdigit():
            continue
        raw.append({"text": t, "label": label, "start": ent.start_char, "end": ent.end_char})

    # Fusionner adjacentes + dédupliquer
    merged = merge_adjacent(raw)
    seen, unique = set(), []
    for e in merged:
        key = (e["text"].lower(), e["label"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    counts = {"PERSON": 0, "ORG": 0, "LOC": 0, "DATE": 0, "MISC": 0}
    for e in unique:
        if e["label"] in counts:
            counts[e["label"]] += 1

    return {
        "entities": unique,
        "counts":   counts,
        "total":    len(unique),
        "model":    "fr_core_news_md",
    }


def _empty() -> dict:
    return {
        "entities": [],
        "counts":   {"PERSON": 0, "ORG": 0, "LOC": 0, "DATE": 0, "MISC": 0},
        "total":    0,
        "model":    "fr_core_news_md",
    }


# ─── CLI ──────────────────────────────────────────────────────────────────────

COLORS = {
    "PERSON": "\033[94m",
    "ORG":    "\033[95m",
    "LOC":    "\033[93m",
    "DATE":   "\033[92m",
    "MISC":   "\033[90m",
}
RESET = "\033[0m"


def _print(result: dict):
    print(f"\n{'='*55}")
    print(f"  NER  |  modèle: {result['model']}  |  total: {result['total']}")
    print(f"{'='*55}")
    if not result["entities"]:
        print("  Aucune entité détectée.\n")
        return
    for label in ["PERSON", "ORG", "LOC", "DATE", "MISC"]:
        ents = [e for e in result["entities"] if e["label"] == label]
        if not ents:
            continue
        c = COLORS.get(label, "")
        print(f"\n  {c}{label} ({result['counts'][label]}){RESET}")
        for e in ents:
            print(f"    • {e['text']}")
    print(f"\n{'='*55}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NER — documents marocains FR")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--text", help="Texte à analyser")
    grp.add_argument("--file", help="Fichier texte à analyser")
    parser.add_argument("--json", action="store_true", help="Sortie JSON")
    args = parser.parse_args()

    txt = args.text if args.text else open(args.file, encoding="utf-8").read()
    res = extract_entities(txt)

    if args.json:
        import json
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print(res)