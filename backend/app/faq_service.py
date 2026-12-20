import random
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import FAQ_CSV_PATH, SIMILARITY_THRESHOLD
from .database import get_connection
from .preprocessing import preprocess_many, preprocess_text


class FAQService:
    def __init__(self, path: Path = FAQ_CSV_PATH) -> None:
        self.path = path
        self.df = pd.DataFrame()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
        self.matrix = None
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        self.df = pd.read_csv(self.path).fillna("")
        if "category" not in self.df.columns:
            self.df["category"] = self.df["intent"]
        processed = preprocess_many(self.df["question"].astype(str).tolist())
        self.matrix = self.vectorizer.fit_transform(processed)

    def answer_for_intent(self, intent: str) -> str | None:
        if self.df.empty:
            return None
        matches = self.df[self.df["intent"] == intent]
        if matches.empty:
            return None
        return str(matches.sample(1, random_state=random.randint(1, 999999)).iloc[0]["answer"])

    def search(self, query: str, limit: int = 8) -> list[dict[str, str | float]]:
        if self.df.empty or self.matrix is None:
            return []
        query_vector = self.vectorizer.transform([preprocess_text(query)])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        top_indices = scores.argsort()[::-1][:limit]
        results = []
        for idx in top_indices:
            row = self.df.iloc[idx]
            results.append(
                {
                    "question": str(row["question"]),
                    "answer": str(row["answer"]),
                    "intent": str(row["intent"]),
                    "category": str(row["category"]),
                    "score": round(float(scores[idx]), 4),
                }
            )
        return results

    def fallback_answer(self, query: str) -> tuple[str | None, float]:
        results = self.search(query, limit=1)
        if not results:
            return None, 0.0
        score = float(results[0]["score"])
        if score < SIMILARITY_THRESHOLD:
            return None, score
        return str(results[0]["answer"]), score


def refresh_faq_table(path: Path = FAQ_CSV_PATH) -> int:
    df = pd.read_csv(path).fillna("")
    if "category" not in df.columns:
        df["category"] = df["intent"]
    with get_connection() as conn:
        conn.execute("DELETE FROM faq_entries")
        conn.executemany(
            "INSERT INTO faq_entries (question, answer, intent, category) VALUES (?, ?, ?, ?)",
            df[["question", "answer", "intent", "category"]].itertuples(index=False, name=None),
        )
    return int(len(df))
