"""TF-IDF vectorizer helpers."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(ngram_range: tuple[int, int] = (1, 2)) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer for preprocessed chatbot questions."""

    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2",
    )
