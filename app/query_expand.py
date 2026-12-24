"""Code-mixed query expansion: Hinglish/Tenglish terms -> English corpus terms.

BM25 is lexical and the corpus is English, so 'fees eppudu' must also search
'last date'. This glossary is the cheap, deterministic fix; Mayura translation
of the full query is the API-based upgrade (see sarvam_client.translate).
"""
import re

GLOSSARY = {
    # Telugu-English (Tenglish)
    "eppudu": "when last date timing",
    "entha": "how much minimum fee cost",
    "enni": "how many maximum",
    "ekkada": "where",
    "ela": "how",
    "evvaru": "who eligible",
    "evaru": "who eligible",
    "undali": "required minimum",
    "teyali": "pay",
    "kattali": "pay fee",
    "kattukovacha": "pay allowed",
    "gantalaki": "time PM AM",
    "rayalante": "eligible examination",
    "rayochu": "eligible allowed register",
    "teesukovachu": "borrow issue",
    "istaru": "released served open",
    "padutundi": "fine applies penalty",
    "lekunda": "without",
    "pettaru": "open released",
    "veltharu": "go",
    "dorkutunda": "available get allowed",
    "dorukutundi": "available get allowed",
    "ayithe": "if",
    "tiffin": "breakfast",
    "bhojanam": "lunch dinner meal",
    "selavu": "leave",
    "gadi": "room",
    "pariksha": "examination exam",
    "dharalu": "fees price",
    "dhara": "fee price",
    "mundu": "before advance",
    "taruvatha": "after",
    "roju": "day days",
    "rojulu": "days",
    # Kannada-English (Kanglish)
    "yavaga": "when last date timing",
    "yaavaga": "when last date timing",
    "eshtu": "how much many minimum fee cost",
    "elli": "where",
    "hege": "how",
    "yaaru": "who eligible",
    "beku": "required want minimum",
    "beda": "not allowed without",
    "illa": "no not without",
    "aagutte": "can allowed happens",
    "aagutta": "can allowed happens",
    "hogbeku": "must go",
    "sigutte": "available get released served",
    "sigutta": "available get released served",
    "katbeku": "pay fee",
    "kattbeku": "pay fee",
    "gantege": "time PM AM",
    "gante": "time PM AM",
    "dina": "day days",
    "dinagalu": "days",
    "bareyoke": "eligible examination write",
    "bareyuvudakke": "eligible examination write",
    "nalli": "in",
    "thogobahudu": "borrow issue",
    "togobahudu": "borrow issue",
    "tiffin": "breakfast",
    "oota": "lunch dinner meal",
    "tindi": "breakfast",
    "raja": "leave",
    "kone": "last",
    "modalu": "before advance",
    "mele": "above after",
    "dandu": "fine penalty",
    "hall": "hall tickets",
    # Hindi-English (Hinglish)
    "kab": "when last date timing",
    "kitna": "how much fee cost",
    "kitni": "how much minimum",
    "kitne": "how many maximum",
    "kahan": "where",
    "kaise": "how",
    "kaun": "who eligible",
    "kya": "what",
    "chahiye": "required minimum",
    "bharna": "pay",
    "bharne": "pay fee",
    "baje": "time PM AM",
    "milega": "eligible released served",
    "milta": "served available",
    "sakta": "can allowed",
    "sakti": "can allowed",
    "band": "closes close",
    "khulta": "opens open",
    "nashta": "breakfast",
    "khana": "lunch dinner mess meal",
    "chutti": "leave",
    "kamra": "room",
    "paise": "fee rupees",
    "paisa": "fee rupees",
    "bina": "without",
    "pehle": "before advance",
    "baad": "after",
    "din": "day days",
    "dene": "give pay",
    "submit": "submitted",
    "apply": "application applications",
    "register": "registration",
    "reval": "revaluation",
    "hallticket": "hall tickets",
}

_SPLIT_RE = re.compile(r"[a-z0-9\u0900-\u097F\u0C00-\u0C7F]+")


def expand(query: str) -> str:
    """Append English synonyms for known Hinglish/Tenglish query tokens."""
    seen: set[str] = set()
    extra: list[str] = []
    for tok in _SPLIT_RE.findall(query.lower()):
        if tok in GLOSSARY and tok not in seen:
            seen.add(tok)
            extra.append(GLOSSARY[tok])
    return query + (" " + " ".join(extra) if extra else "")
