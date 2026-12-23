"""SQLite persistence layer for prediction history."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from config import DB_PATH


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the predictions table if it does not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_text TEXT NOT NULL,
                predicted_sentiment TEXT NOT NULL,
                model_used TEXT NOT NULL,
                confidence REAL NOT NULL,
                positive_prob REAL NOT NULL,
                negative_prob REAL NOT NULL,
                latency_ms REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC)"
        )
        conn.commit()


def save_prediction(
    input_text: str,
    predicted_sentiment: str,
    model_used: str,
    confidence: float,
    positive_prob: float,
    negative_prob: float,
    latency_ms: float = 0.0,
    db_path: Path = DB_PATH,
) -> Dict:
    """Insert a prediction record into SQLite and return the stored row."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                input_text, predicted_sentiment, model_used,
                confidence, positive_prob, negative_prob, latency_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                input_text,
                predicted_sentiment,
                model_used,
                round(float(confidence), 2),
                round(float(positive_prob), 4),
                round(float(negative_prob), 4),
                round(float(latency_ms), 3),
                created_at,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def get_history(
    search: str = "",
    sentiment: str = "",
    model: str = "",
    limit: int = 100,
    db_path: Path = DB_PATH,
) -> List[Dict]:
    """Query prediction history with optional search, sentiment, and model filters."""
    init_db(db_path)
    clauses = []
    params: List = []

    if search and search.strip():
        clauses.append("LOWER(input_text) LIKE ?")
        params.append(f"%{search.strip().lower()}%")

    if sentiment and sentiment.strip() and sentiment.lower() != "all":
        clauses.append("LOWER(predicted_sentiment) = ?")
        params.append(sentiment.strip().lower())

    if model and model.strip() and model.lower() != "all":
        clauses.append("LOWER(model_used) = ?")
        params.append(model.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(int(limit), 500))
    params.append(safe_limit)

    query = f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ?"
    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_history_summary(db_path: Path = DB_PATH) -> Dict:
    """Return aggregate counts for saved predictions."""
    init_db(db_path)
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        pos = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE predicted_sentiment = 'Positive'"
        ).fetchone()[0]
        neg = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE predicted_sentiment = 'Negative'"
        ).fetchone()[0]
    return {"total": int(total), "positive": int(pos), "negative": int(neg)}


def clear_history(db_path: Path = DB_PATH) -> int:
    """Delete all saved predictions and return number of deleted rows."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM predictions")
        conn.commit()
        return int(cur.rowcount)
