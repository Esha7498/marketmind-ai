"""
Database layer — SQLite schema setup and reusable query helpers.
All tables are created here on first run.
"""
import sqlite3
import pandas as pd
from contextlib import contextmanager
from src.config import DB_PATH


# ─── Schema ───────────────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    url          TEXT NOT NULL,
    published_at TEXT NOT NULL,
    section      TEXT NOT NULL,
    word_count   INTEGER DEFAULT 0,
    body_text    TEXT,
    processed    INTEGER DEFAULT 0,
    fetched_at   TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sentiments (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id TEXT NOT NULL UNIQUE,
    positive   REAL DEFAULT 0,
    negative   REAL DEFAULT 0,
    neutral    REAL DEFAULT 0,
    label      TEXT,
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE TABLE IF NOT EXISTS entities (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id TEXT NOT NULL,
    text       TEXT NOT NULL,
    label      TEXT NOT NULL,
    FOREIGN KEY (article_id) REFERENCES articles(id)
);

CREATE TABLE IF NOT EXISTS daily_stats (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    date          TEXT NOT NULL,
    section       TEXT NOT NULL,
    article_count INTEGER DEFAULT 0,
    avg_positive  REAL DEFAULT 0,
    avg_negative  REAL DEFAULT 0,
    avg_neutral   REAL DEFAULT 0,
    UNIQUE(date, section)
);

CREATE INDEX IF NOT EXISTS idx_articles_section    ON articles(section);
CREATE INDEX IF NOT EXISTS idx_articles_published  ON articles(published_at);
CREATE INDEX IF NOT EXISTS idx_articles_processed  ON articles(processed);
CREATE INDEX IF NOT EXISTS idx_entities_label      ON entities(label);
CREATE INDEX IF NOT EXISTS idx_daily_date          ON daily_stats(date);
"""


@contextmanager
def get_conn():
    """Context manager for safe SQLite connections."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """Create all tables if they don't exist."""
    with get_conn() as conn:
        conn.executescript(SCHEMA)
    print(f"[DB] Initialised at {DB_PATH}")


def run_query(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Execute a SELECT and return a DataFrame. Used by the LLM agent."""
    with get_conn() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_article_count() -> int:
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]


def get_unprocessed_ids(limit: int = 500) -> list:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id FROM articles WHERE processed = 0 LIMIT ?", (limit,)
        ).fetchall()
    return [r["id"] for r in rows]


def mark_processed(article_ids: list):
    with get_conn() as conn:
        conn.executemany(
            "UPDATE articles SET processed = 1 WHERE id = ?",
            [(aid,) for aid in article_ids]
        )


def get_daily_stats_df() -> pd.DataFrame:
    return run_query(
        "SELECT date, section, article_count, avg_positive, avg_negative, avg_neutral "
        "FROM daily_stats ORDER BY date ASC"
    )


def get_top_entities(label: str = "ORG", top_n: int = 20,
                     days: int = 7) -> pd.DataFrame:
    return run_query(
        """
        SELECT e.text, e.label, COUNT(*) AS mentions
        FROM entities e
        JOIN articles a ON e.article_id = a.id
        WHERE e.label = ?
          AND a.published_at >= datetime('now', ? || ' days')
        GROUP BY e.text
        ORDER BY mentions DESC
        LIMIT ?
        """,
        (label, f"-{days}", top_n)
    )


def get_recent_articles(days: int = 7, section: str = None) -> pd.DataFrame:
    if section:
        return run_query(
            """
            SELECT a.title, a.url, a.published_at, a.section,
                   s.label AS sentiment, s.positive, s.negative
            FROM articles a
            LEFT JOIN sentiments s ON a.id = s.article_id
            WHERE a.published_at >= datetime('now', ? || ' days')
              AND a.section = ?
            ORDER BY a.published_at DESC
            LIMIT 50
            """,
            (f"-{days}", section)
        )
    return run_query(
        """
        SELECT a.title, a.url, a.published_at, a.section,
               s.label AS sentiment, s.positive, s.negative
        FROM articles a
        LEFT JOIN sentiments s ON a.id = s.article_id
        WHERE a.published_at >= datetime('now', ? || ' days')
        ORDER BY a.published_at DESC
        LIMIT 100
        """,
        (f"-{days}",)
    )
