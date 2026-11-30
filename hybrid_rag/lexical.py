import re
import unicodedata

TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
COMPOUND_SEPARATOR = re.compile(r"[-_.]")

SPANISH_STOPWORDS = frozenset(
    [
        "a",
        "al",
        "algo",
        "ante",
        "antes",
        "como",
        "con",
        "contra",
        "cual",
        "cuando",
        "cuanto",
        "cuanta",
        "cuantos",
        "de",
        "del",
        "desde",
        "donde",
        "dos",
        "e",
        "el",
        "ella",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "este",
        "esto",
        "fue",
        "ha",
        "hace",
        "hacer",
        "hago",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "muy",
        "ni",
        "no",
        "nos",
        "o",
        "otra",
        "otro",
        "para",
        "pasa",
        "pero",
        "por",
        "porque",
        "puede",
        "pueden",
        "que",
        "se",
        "si",
        "sin",
        "sobre",
        "son",
        "su",
        "sus",
        "tambien",
        "te",
        "tengo",
        "tiene",
        "tienen",
        "todo",
        "todos",
        "tu",
        "un",
        "una",
        "uno",
        "unos",
        "y",
        "ya",
    ]
)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def bm25_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in TOKEN.findall(strip_accents(text.lower())):
        parts = [part for part in COMPOUND_SEPARATOR.split(token) if part]
        if len(parts) > 1:
            tokens.append(token)
        tokens.extend(part for part in parts if part not in SPANISH_STOPWORDS)
    return tokens
