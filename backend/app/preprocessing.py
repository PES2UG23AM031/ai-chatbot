import re
from functools import lru_cache
from typing import Iterable

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "to", "of", "for", "in", "on",
    "at", "by", "with", "and", "or", "can", "could", "would", "should",
    "i", "me", "my", "we", "our", "you", "your", "please", "tell", "about",
    "what", "how", "when", "where", "who", "do", "does", "did",
}


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        return FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_tokens(text: str) -> list[str]:
    words = wordpunct_tokenize(normalize_text(text))
    stopwords = get_stopwords()
    lemmatizer = get_lemmatizer()
    tokens: list[str] = []
    for word in words:
        if len(word) <= 1 or word in stopwords:
            continue
        try:
            word = lemmatizer.lemmatize(word)
        except LookupError:
            pass
        tokens.append(word)
    return tokens


def preprocess_text(text: str) -> str:
    return " ".join(preprocess_tokens(text))


def preprocess_many(texts: Iterable[str]) -> list[str]:
    return [preprocess_text(text) for text in texts]


def ensure_nltk_data() -> None:
    for package in ("wordnet", "omw-1.4", "stopwords"):
        try:
            nltk.data.find(f"corpora/{package}")
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                continue
