"""
NLP processing pipeline.

Three sub-modules loaded lazily to avoid unnecessary model downloads:
  1. EntityExtractor  — spaCy NER  (ORG, PERSON, GPE, PRODUCT)
  2. SentimentAnalyzer — FinBERT   (positive / negative / neutral)
  3. EmbeddingGenerator — all-MiniLM-L6-v2

All models are downloaded on first use and cached by HuggingFace / spaCy.
"""
import sqlite3
import pandas as pd
from typing import List, Dict
from tqdm import tqdm

from src.config import (
    SPACY_MODEL, SENTIMENT_MODEL, EMBEDDING_MODEL,
    NLP_BATCH_SIZE, DB_PATH
)
from src.database import get_conn, get_unprocessed_ids, mark_processed


# ─── Lazy model holders ───────────────────────────────────────────────────────

_nlp       = None
_sentiment = None
_embedder  = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load(SPACY_MODEL)
    return _nlp


def _get_sentiment():
    global _sentiment
    if _sentiment is None:
        from transformers import pipeline
        _sentiment = pipeline(
            "text-classification",
            model=SENTIMENT_MODEL,
            tokenizer=SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
            top_k=None,          # return all three labels
            device=-1            # CPU; set to 0 for GPU
        )
    return _sentiment


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


# ─── NER ──────────────────────────────────────────────────────────────────────

ENTITY_LABELS = {"ORG", "PERSON", "GPE", "PRODUCT", "EVENT"}

def extract_entities(texts: List[str], article_ids: List[str]) -> List[Dict]:
    """Run spaCy NER over a batch of texts. Returns entity rows for DB."""
    nlp   = _get_nlp()
    rows  = []
    seen  = set()  # deduplicate (article_id, text, label)

    for doc, aid in zip(nlp.pipe(texts, batch_size=32), article_ids):
        for ent in doc.ents:
            if ent.label_ not in ENTITY_LABELS:
                continue
            key = (aid, ent.text.strip(), ent.label_)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "article_id": aid,
                "text":       ent.text.strip(),
                "label":      ent.label_,
            })
    return rows


def save_entities(rows: List[Dict]):
    with get_conn() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO entities (article_id, text, label) VALUES (:article_id, :text, :label)",
            rows
        )


# ─── Sentiment ────────────────────────────────────────────────────────────────

def _parse_finbert(result: List[Dict]) -> Dict:
    """Convert FinBERT output to {positive, negative, neutral, label}."""
    scores = {r["label"].lower(): r["score"] for r in result}
    label  = max(scores, key=scores.get)
    return {
        "positive": scores.get("positive", 0),
        "negative": scores.get("negative", 0),
        "neutral":  scores.get("neutral",  0),
        "label":    label,
    }


def run_sentiment(texts: List[str], article_ids: List[str]) -> List[Dict]:
    """Run FinBERT over texts, return sentiment rows for DB."""
    sentiment = _get_sentiment()
    rows = []

    # FinBERT expects non-empty strings
    clean   = [t[:512] if t else "no content" for t in texts]
    results = sentiment(clean, batch_size=NLP_BATCH_SIZE)

    for result, aid in zip(results, article_ids):
        parsed = _parse_finbert(result)
        parsed["article_id"] = aid
        rows.append(parsed)

    return rows


def save_sentiments(rows: List[Dict]):
    with get_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO sentiments
                (article_id, positive, negative, neutral, label)
            VALUES
                (:article_id, :positive, :negative, :neutral, :label)
            """,
            rows
        )


# ─── Embeddings (stored in ChromaDB, not SQLite) ─────────────────────────────

def generate_embeddings(texts: List[str]) -> list:
    """Generate sentence embeddings. Returns list of float vectors."""
    embedder = _get_embedder()
    return embedder.encode(texts, batch_size=NLP_BATCH_SIZE,
                           show_progress_bar=False).tolist()


# ─── Main processing loop ─────────────────────────────────────────────────────

def process_unprocessed(batch_size: int = 200, index_vectors: bool = True):
    """
    Fetch unprocessed articles from DB, run NER + sentiment,
    save results, optionally index embeddings in ChromaDB.
    """
    from src.vector_store import VectorStore

    article_ids = get_unprocessed_ids(limit=batch_size)
    if not article_ids:
        print("[NLP] No unprocessed articles found.")
        return

    # Fetch text for these IDs
    with get_conn() as conn:
        placeholders = ",".join("?" * len(article_ids))
        rows = conn.execute(
            f"SELECT id, title, body_text, section FROM articles WHERE id IN ({placeholders})",
            article_ids
        ).fetchall()

    df = pd.DataFrame([dict(r) for r in rows])

    # Use title + first 400 chars of body for NLP
    df["nlp_text"] = (
        df["title"].fillna("") + ". " + df["body_text"].fillna("").str[:400]
    )

    print(f"[NLP] Processing {len(df)} articles ...")
    texts = df["nlp_text"].tolist()
    ids   = df["id"].tolist()

    # NER
    print("  → NER ...")
    entity_rows = extract_entities(texts, ids)
    save_entities(entity_rows)
    print(f"  → {len(entity_rows)} entities saved.")

    # Sentiment
    print("  → Sentiment ...")
    sentiment_rows = run_sentiment(texts, ids)
    save_sentiments(sentiment_rows)
    print("  → Sentiments saved.")

    # Embeddings → ChromaDB
    if index_vectors:
        print("  → Embeddings → ChromaDB ...")
        embeddings = generate_embeddings(texts)
        vs = VectorStore()
        vs.add(
            ids        = ids,
            embeddings = embeddings,
            metadatas  = df[["title","section","published_at"]].to_dict("records"),
            documents  = df["nlp_text"].tolist(),
        )
        print("  → Indexed in ChromaDB.")

    mark_processed(ids)
    print(f"[NLP] Done — {len(df)} articles processed.")
