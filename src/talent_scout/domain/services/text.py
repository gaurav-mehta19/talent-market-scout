import html
import re
import unicodedata

_TAG_PATTERN = re.compile(r"<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"[a-z0-9+#]+")

SENIORITY_WORDS = frozenset(
    {
        "senior",
        "sr",
        "junior",
        "jr",
        "lead",
        "principal",
        "staff",
        "head",
        "chief",
        "associate",
        "assistant",
        "intern",
        "trainee",
        "graduate",
        "entry",
        "level",
        "mid",
        "i",
        "ii",
        "iii",
        "iv",
    }
)

STOP_WORDS = frozenset({"and", "or", "of", "the", "a", "an", "for", "in", "at", "to", "with", "&"})


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    without_tags = _TAG_PATTERN.sub(" ", value)
    unescaped = html.unescape(without_tags)
    normalized = unicodedata.normalize("NFKC", unescaped)
    return _WHITESPACE_PATTERN.sub(" ", normalized).strip()


def tokenize(value: str) -> list[str]:
    return _TOKEN_PATTERN.findall(clean_text(value).lower())


def core_title_tokens(title: str) -> frozenset[str]:
    return frozenset(
        token
        for token in tokenize(title)
        if token not in SENIORITY_WORDS and token not in STOP_WORDS
    )


def normalize_key(value: str | None) -> str:
    return " ".join(tokenize(value or ""))


def slugify(value: str) -> str:
    return "-".join(tokenize(value)) or "run"
