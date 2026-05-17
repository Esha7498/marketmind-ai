"""
Bootstrap script — run ONCE before starting the Streamlit app.

What it does (in order):
  1. Initialise the SQLite database
  2. Fetch 45 days of articles from The Guardian API
  3. Save raw articles to DB
  4. Run NLP: NER, FinBERT sentiment, sentence embeddings → ChromaDB
  5. Rebuild daily_stats aggregates
  6. Train XGBoost forecasting models
  7. Run anomaly detection smoke-test

Runtime: ~15–25 minutes on CPU (dominated by FinBERT inference).
Set --fast flag to skip FinBERT and use a lighter sentiment model.

Usage:
    python scripts/bootstrap.py
    python scripts/bootstrap.py --fast    # skip FinBERT, use TextBlob
    python scripts/bootstrap.py --days 7  # only fetch last 7 days
"""
import sys
import time
import argparse
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database   import init_db, get_article_count
from src.ingestion  import fetch_all
from src.pipeline   import run_pipeline, recompute_daily_stats
from src.forecaster import train_all, detect_anomalies


def run(days: int = 45, fast: bool = False):
    print("=" * 60)
    print("  MarketMind AI — Bootstrap")
    print("=" * 60)
    t0 = time.time()

    # 1. Init DB
    print("\n[1/6] Initialising database ...")
    init_db()

    # 2. Fetch articles
    print(f"\n[2/6] Fetching articles ({days} days back) ...")
    articles = fetch_all(days_back=days)
    if not articles:
        print("  ERROR: No articles fetched. Check your GUARDIAN_API_KEY in .env")
        sys.exit(1)

    # 3. Save to DB
    print("\n[3/6] Running ETL pipeline ...")
    inserted = run_pipeline(articles)
    total    = get_article_count()
    print(f"  Total articles in DB: {total}")

    # 4. NLP processing
    print("\n[4/6] Running NLP (NER + Sentiment + Embeddings) ...")
    print("  This is the longest step (~15 min on CPU). Get a coffee ☕")

    if fast:
        print("  --fast flag set: using lightweight sentiment (skipping FinBERT)")
        _fast_sentiment()
    else:
        from src.nlp_processor import process_unprocessed
        # Process in chunks to show progress
        while True:
            from src.database import get_unprocessed_ids
            remaining = get_unprocessed_ids(limit=1)
            if not remaining:
                break
            process_unprocessed(batch_size=200, index_vectors=True)

    # 5. Daily stats
    print("\n[5/6] Rebuilding daily stats ...")
    recompute_daily_stats()

    # 6. Train models
    print("\n[6/6] Training XGBoost forecasters ...")
    train_all()

    # Smoke test
    print("\n[Smoke test] Anomaly detection ...")
    anomalies = detect_anomalies()
    if not anomalies.empty:
        print(f"  Found {len(anomalies)} anomalous days in recent data.")
        print(anomalies.to_string(index=False))
    else:
        print("  No anomalies detected.")

    elapsed = round(time.time() - t0)
    print(f"\n{'='*60}")
    print(f"  Bootstrap complete in {elapsed//60}m {elapsed%60}s")
    print(f"  Articles in DB:   {get_article_count()}")
    print(f"  Ready to run:     streamlit run app.py")
    print(f"{'='*60}\n")


def _fast_sentiment():
    """
    Lightweight fallback: use TextBlob polarity instead of FinBERT.
    Still saves to the sentiments table in the same format.
    """
    try:
        from textblob import TextBlob
    except ImportError:
        print("  Installing textblob ...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "textblob", "-q"])
        from textblob import TextBlob

    from src.database import get_unprocessed_ids, get_conn, mark_processed
    import pandas as pd

    ids = get_unprocessed_ids(limit=5000)
    if not ids:
        return

    with get_conn() as conn:
        placeholders = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT id, title, body_text FROM articles WHERE id IN ({placeholders})",
            ids
        ).fetchall()

    sentiment_rows = []
    for row in rows:
        text      = (row["title"] or "") + " " + (row["body_text"] or "")[:300]
        polarity  = TextBlob(text).sentiment.polarity
        positive  = max(0, polarity)
        negative  = max(0, -polarity)
        neutral   = 1 - abs(polarity)
        label     = "positive" if polarity > 0.1 else ("negative" if polarity < -0.1 else "neutral")
        sentiment_rows.append({
            "article_id": row["id"],
            "positive": positive, "negative": negative,
            "neutral": neutral, "label": label
        })

    with get_conn() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO sentiments (article_id, positive, negative, neutral, label) "
            "VALUES (:article_id, :positive, :negative, :neutral, :label)",
            sentiment_rows
        )

    # Embeddings with sentence-transformers (still needed for RAG)
    print("  Generating embeddings for ChromaDB ...")
    from src.nlp_processor import generate_embeddings, extract_entities, save_entities
    from src.vector_store import VectorStore
    import pandas as pd

    df = pd.DataFrame([dict(r) for r in rows])
    df["nlp_text"] = df["title"].fillna("") + ". " + df["body_text"].fillna("").str[:400]

    # NER
    entity_rows = extract_entities(df["nlp_text"].tolist(), df["id"].tolist())
    save_entities(entity_rows)

    # Embeddings
    embeddings = generate_embeddings(df["nlp_text"].tolist())

    # Need published_at and section for metadata
    with get_conn() as conn:
        placeholders = ",".join("?" * len(df["id"].tolist()))
        meta_rows = conn.execute(
            f"SELECT id, section, published_at FROM articles WHERE id IN ({placeholders})",
            df["id"].tolist()
        ).fetchall()
    meta_df = pd.DataFrame([dict(r) for r in meta_rows]).set_index("id")

    metadatas = []
    for aid in df["id"].tolist():
        m = meta_df.loc[aid] if aid in meta_df.index else {}
        metadatas.append({
            "title":        df[df["id"]==aid]["title"].values[0],
            "section":      str(m.get("section", "")),
            "published_at": str(m.get("published_at", "")),
        })

    vs = VectorStore()
    vs.add(ids=df["id"].tolist(), embeddings=embeddings,
           metadatas=metadatas, documents=df["nlp_text"].tolist())

    mark_processed(df["id"].tolist())
    print(f"  Fast NLP complete — {len(df)} articles processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap MarketMind AI")
    parser.add_argument("--days", type=int, default=45,
                        help="Days of history to fetch (default: 45)")
    parser.add_argument("--fast", action="store_true",
                        help="Use TextBlob instead of FinBERT (faster, less accurate)")
    args = parser.parse_args()
    run(days=args.days, fast=args.fast)
