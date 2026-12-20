import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .config import DB_PATH


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Path = DB_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                intent TEXT NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message TEXT NOT NULL,
                response TEXT NOT NULL,
                rating INTEGER NOT NULL,
                comment TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS faq_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                intent TEXT NOT NULL,
                category TEXT NOT NULL
            )
            """
        )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_conversation(session_id: str, message: str, response: str, intent: str, confidence: float, source: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations (session_id, user_message, bot_response, intent, confidence, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, message, response, intent, confidence, source, now_iso()),
        )


def save_feedback(session_id: str, message: str, response: str, rating: int, comment: str | None) -> None:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO feedback (session_id, message, response, rating, comment, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, message, response, rating, comment, now_iso()),
        )


def stats() -> dict[str, int | float]:
    with get_connection() as conn:
        conversations = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        feedback = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        avg_rating = conn.execute("SELECT AVG(rating) FROM feedback").fetchone()[0] or 0
        faq_count = conn.execute("SELECT COUNT(*) FROM faq_entries").fetchone()[0]
    return {
        "conversations": conversations,
        "feedback": feedback,
        "average_rating": round(float(avg_rating), 2),
        "faq_entries": faq_count,
    }
