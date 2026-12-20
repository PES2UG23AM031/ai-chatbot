"""Reusable NLTK text preprocessing utilities."""

from __future__ import annotations

import logging
import re
import string
from functools import lru_cache
from typing import Iterable

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

logger = logging.getLogger(__name__)

FALLBACK_STOPWORDS: set[str] = {
    "a", "an", "the", "is", "are", "am", "to", "of", "for", "in", "on",
    "at", "by", "with", "and", "or", "can", "could", "would", "should",
    "i", "me", "my", "we", "our", "you", "your", "please", "tell",
    "about", "what", "how", "when", "where", "who", "do", "does", "did",
    "be", "been", "being", "this", "that", "there", "here", "it", "as",
}


def ensure_nltk_data(download: bool = True) -> None:
    """Ensure required NLTK corpora are available.

    The preprocessing functions still work with built-in fallbacks if downloads
    are unavailable, which keeps training functional in offline environments.
    """

    packages = {"stopwords": "corpora/stopwords", "wordnet": "corpora/wordnet", "omw-1.4": "corpora/omw-1.4"}
    for package, resource in packages.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            if not download:
                continue
            try:
                logger.info("Downloading NLTK package: %s", package)
                nltk.download(package, quiet=True)
            except Exception as exc:  # pragma: no cover - depends on local network
                logger.warning("Could not download NLTK package %s: %s", package, exc)


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return English stopwords from NLTK, with a local fallback."""

    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        logger.warning("NLTK stopwords not found; using fallback stopword list.")
        return FALLBACK_STOPWORDS


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    """Return a cached WordNet lemmatizer."""

    return WordNetLemmatizer()


def to_lowercase(text: str) -> str:
    """Convert text to lowercase."""

    return str(text).lower()


def remove_punctuation(text: str) -> str:
    """Replace punctuation with spaces."""

    return text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))


def remove_numbers(text: str) -> str:
    """Remove numeric characters."""

    return re.sub(r"\d+", " ", text)


def remove_special_characters(text: str) -> str:
    """Remove non-alphabetic characters left after punctuation and number cleanup."""

    return re.sub(r"[^a-zA-Z\s]", " ", text)


def remove_extra_spaces(text: str) -> str:
    """Collapse repeated whitespace."""

    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Tokenize text using NLTK's word punctuation tokenizer."""

    return wordpunct_tokenize(text)


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    """Remove stopwords and one-character tokens."""

    stopwords = get_stopwords()
    return [token for token in tokens if len(token) > 1 and token not in stopwords]


def lemmatize_tokens(tokens: Iterable[str]) -> list[str]:
    """Lemmatize tokens with WordNet, falling back to original tokens if needed."""

    lemmatizer = get_lemmatizer()
    lemmatized: list[str] = []
    for token in tokens:
        try:
            lemmatized.append(lemmatizer.lemmatize(token))
        except LookupError:
            lemmatized.append(token)
    return lemmatized


def normalize_text(text: str) -> str:
    """Apply lowercase, punctuation, number, special character, and space cleanup."""

    cleaned = to_lowercase(text)
    cleaned = remove_punctuation(cleaned)
    cleaned = remove_numbers(cleaned)
    cleaned = remove_special_characters(cleaned)
    return remove_extra_spaces(cleaned)


def preprocess_text(text: str) -> str:
    """Preprocess text into a normalized lemmatized token string."""

    normalized = normalize_text(text)
    tokens = tokenize(normalized)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


def preprocess_many(texts: Iterable[str]) -> list[str]:
    """Preprocess a collection of text values."""

    return [preprocess_text(text) for text in texts]
