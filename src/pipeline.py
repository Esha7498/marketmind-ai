"""
ETL pipeline.
Takes raw article dicts from the ingestion layer,
cleans them, deduplicates against the DB, saves, and
recomputes daily_stats aggregates.
"""
import re
import sqlite3
import pandas as pd
from typing import List, Dict
from src.config import DB_PATH
from src.database import get_conn


# ─── Text cleaning ────────────────────────────────────────────────────────────

_PUNCT_RE  = re.compile(r"[^\w\s.,!?;:'\"-]")
_SPACE_RE  = re.compile(r"\s+")
_URL_RE    = re.compile(r"https?://\S+")

def clean_text(raw: str) -> str:
    """Minimal text cleaning: strip URLs, collapse whitespace."""
    if not raw:
        return ""
    text = _URL_RE.sub(" ", raw)
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text)
    return text.strip()


# ─── Deduplication ────────────────────────────────────────────────────────────

def _get_existing_ids() -> set:
    with get_conn() as conn:
        rows = conn.execute("SELECT id FROM articles").fetchall()
    return {r["id"] for r in rows}


# ─── Save to DB ───────────────────────────────────────────────────────────────

def save_articles(articles: List[Dict]) -> int:
    """
    Insert new articles (skip duplicates).
    Returns number of rows inserted.
    """
    if not articles:
        return 0

    existing = _get_existing_ids()
    new_rows  = [a for a in articles if a["id"] not in existing]

    if not new_rows:
        print("[ETL] No new articles to insert.")
        return 0

    # clean body text before saving
    for a in new_rows:
        a["body_text"] = clean_text(a.get("body_text", ""))

    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO articles
                (id, title, url, published_at, section, word_count, body_text)
            VALUES
                (:id, :title, :url, :published_at, :section, :word_count, :body_text)
            """,
            new_rows
        )

    print(f"[ETL] Inserted {len(new_rows)} new articles (skipped {len(articles)-len(new_rows)} dupes).")
    return len(new_rows)


# ─── Daily stats aggregation ──────────────────────────────────────────────────

def recompute_daily_stats():
    """
    Rebuild the daily_stats table from articles + sentiments.
    Should be called after NLP processing is complete.
    """
    sql = """
        SELECT
            date(a.published_at)  AS date,
            a.section,
            COUNT(a.id)           AS article_count,
            AVG(COALESCE(s.positive, 0)) AS avg_positive,
            AVG(COALESCE(s.negative, 0)) AS avg_negative,
            AVG(COALESCE(s.neutral,  0)) AS avg_neutral
        FROM articles a
        LEFT JOIN sentiments s ON a.id = s.article_id
        GROUP BY date(a.published_at), a.section
    """
    with get_conn() as conn:
        df = pd.read_sql_query(sql, conn)
        # upsert
        for _, row in df.iterrows():
            conn.execute(
                """
                INSERT INTO daily_stats
                    (date, section, article_count, avg_positive, avg_negative, avg_neutral)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, section) DO UPDATE SET
                    article_count = excluded.article_count,
                    avg_positive  = excluded.avg_positive,
                    avg_negative  = excluded.avg_negative,
                    avg_neutral   = excluded.avg_neutral
                """,
                (row["date"], row["section"], int(row["article_count"]),
                 float(row["avg_positive"]), float(row["avg_negative"]),
                 float(row["avg_neutral"]))
            )

    print(f"[ETL] daily_stats rebuilt — {len(df)} rows.")


# ─── Convenience wrapper ──────────────────────────────────────────────────────

def run_pipeline(raw_articles: List[Dict]) -> int:
    """Full ETL: clean → dedupe → save. Returns inserted count."""
    inserted = save_articles(raw_articles)
    return inserted
