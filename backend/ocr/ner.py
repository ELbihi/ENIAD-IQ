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

# Section-header / abbreviation artifacts that spaCy occasionally tags as
# entities (Roman numeral list markers, common French doc abbreviations).
ROMAN_NUMERALS = {
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
}
JUNK_TOKENS = {"réf", "n°", "tél", "fax", "art", "page", "domaine"}

# Generic section-heading nouns that spaCy sometimes tags as ORG/MISC —
# they describe document structure, not real entities.
SECTION_WORDS = {
    "introduction", "conclusion", "recommandations", "résultats",
    "indicateurs", "résumé", "sommaire", "bilan", "perspectives",
    "difficultés", "annexe", "annexes", "observations", "remarques",
    "activités réalisées", "activités",
}

# "V. Recommandations" → "Recommandations" — strips a leading Roman-numeral
# list marker (e.g. "I.", "IV.") that spaCy glues onto the entity that follows it.
LEADING_NUMERAL_RE = re.compile(r"^[IVXLCDM]{1,4}\.\s*")

# ── Date patterns (spaCy's fr_core_news_md frequently misses numeric dates) ──
DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(
        r"\b\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|juillet|"
        r"août|septembre|octobre|novembre|décembre)\s+\d{4}\b",
        re.IGNORECASE,
    ),
]


def _is_junk(text: str) -> bool:
    stripped = text.strip(" .:°")
    if stripped.upper() in ROMAN_NUMERALS:
        return True
    if stripped.lower() in JUNK_TOKENS or stripped.lower() in SECTION_WORDS:
        return True
    return False


def find_dates(text: str) -> list[dict]:
    """Regex-based date detection as a fallback for the spaCy model's gaps."""
    found = []
    for pattern in DATE_PATTERNS:
        for m in pattern.finditer(text):
            found.append({"text": m.group(), "label": "DATE", "start": m.start(), "end": m.end()})
    return found


# ─── Nettoyage texte OCR ───────────────────────────────────────────────────────

def preprocess_text(text: str, max_chars: int = 50_000) -> str:
    text = re.sub(r'\n{3,}',   '\n\n', text)   # sauts de ligne multiples
    text = re.sub(r'[-=_]{4,}', '',    text)   # séparateurs ────
    text = re.sub(r'(?i)(page\s*\d+\s*/\s*\d+|-\s*\d+\s*-)', '', text)
    text = re.sub(r'[ \t]{2,}', ' ',   text)
    return text[:max_chars].strip()


# ─── Fusion entités adjacentes ─────────────────────────────────────────────────

def merge_adjacent(entities: list[dict], source: str) -> list[dict]:
    """
    "Mohamed" (PERSON) + "Alami" (PERSON) → "Mohamed Alami" (PERSON)
    Never merges across a line break — that would glue unrelated text
    (e.g. a heading) onto the previous entity.
    """
    if not entities:
        return []
    merged = [entities[0].copy()]
    for ent in entities[1:]:
        prev = merged[-1]
        gap = source[prev["end"]:ent["start"]]
        if ent["label"] == prev["label"] and len(gap) <= 1 and "\n" not in gap:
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

        # spaCy sometimes returns a span crossing a newline (e.g. a section
        # heading glued to the previous line's entity) — split on "\n" so
        # each line is evaluated as its own candidate instead of merging
        # unrelated text together.
        offset = 0
        for line in ent.text.split("\n"):
            line_start = ent.start_char + offset
            line_end = line_start + len(line)
            offset += len(line) + 1

            t = line.strip()
            stripped_prefix = LEADING_NUMERAL_RE.match(t)
            if stripped_prefix:
                line_start += stripped_prefix.end()
                t = t[stripped_prefix.end():]

            if len(t) < 2 or t.isdigit() or _is_junk(t):
                continue
            raw.append({"text": t, "label": label, "start": line_start, "end": line_end})

    # Compléter avec les dates trouvées par regex (le modèle spaCy en rate
    # beaucoup, notamment au format jj/mm/aaaa), en évitant les doublons
    # avec une entité déjà détectée sur la même zone de texte.
    for date_ent in find_dates(clean):
        overlaps = any(
            date_ent["start"] < e["end"] and date_ent["end"] > e["start"]
            for e in raw
        )
        if not overlaps:
            raw.append(date_ent)
    raw.sort(key=lambda e: e["start"])

    # Fusionner adjacentes + dédupliquer
    merged = merge_adjacent(raw, clean)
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