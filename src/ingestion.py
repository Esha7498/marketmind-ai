"""
Guardian API client.
Fetches articles with full body text across multiple sections.
Free tier: 5,000 req/day — more than enough for this project.
"""
import time
import requests
from datetime import datetime, timedelta
from typing import List, Dict
from tqdm import tqdm
from src.config import (
    GUARDIAN_API_KEY, GUARDIAN_BASE_URL,
    GUARDIAN_SECTIONS, ARTICLES_PER_PAGE, DAYS_HISTORY
)


def _build_params(section: str, from_date: str, to_date: str,
                  page: int = 1) -> dict:
    return {
        "api-key":      GUARDIAN_API_KEY,
        "section":      section,
        "from-date":    from_date,
        "to-date":      to_date,
        "page":         page,
        "page-size":    ARTICLES_PER_PAGE,
        "show-fields":  "body,wordcount,standfirst",
        "order-by":     "newest",
    }


def fetch_section(section: str, from_date: str, to_date: str,
                  max_pages: int = 4) -> List[Dict]:
    """
    Fetch up to max_pages * ARTICLES_PER_PAGE articles for one section.
    Returns a list of raw article dicts ready for the ETL pipeline.
    """
    articles = []
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                GUARDIAN_BASE_URL,
                params=_build_params(section, from_date, to_date, page),
                timeout=15
            )
            resp.raise_for_status()
            data = resp.json()["response"]

            results = data.get("results", [])
            if not results:
                break

            for r in results:
                fields = r.get("fields", {})
                body   = fields.get("body", "") or ""
                # strip basic HTML tags
                import re
                body = re.sub(r"<[^>]+>", " ", body)
                body = re.sub(r"\s+", " ", body).strip()

                articles.append({
                    "id":           r["id"].replace("/", "_"),
                    "title":        r.get("webTitle", ""),
                    "url":          r.get("webUrl", ""),
                    "published_at": r.get("webPublicationDate", ""),
                    "section":      section,
                    "word_count":   int(fields.get("wordcount", 0) or 0),
                    "body_text":    body[:5000],  # cap at 5k chars
                })

            # respect rate limit
            time.sleep(0.2)

            if data.get("currentPage", 1) >= data.get("pages", 1):
                break

        except requests.RequestException as e:
            print(f"  [Guardian] Error fetching {section} page {page}: {e}")
            break

    return articles


def fetch_all(sections: List[str] = None,
              days_back: int = DAYS_HISTORY) -> List[Dict]:
    """
    Fetch articles for all sections going back `days_back` days.
    Shows a progress bar per section.
    """
    sections  = sections or GUARDIAN_SECTIONS
    to_date   = datetime.utcnow().strftime("%Y-%m-%d")
    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    print(f"[Ingest] Fetching {len(sections)} sections from {from_date} → {to_date}")
    all_articles = []

    for section in tqdm(sections, desc="Sections"):
        batch = fetch_section(section, from_date, to_date, max_pages=4)
        all_articles.extend(batch)
        print(f"  {section}: {len(batch)} articles")
        time.sleep(0.5)  # gentle throttle between sections

    print(f"[Ingest] Total fetched: {len(all_articles)}")
    return all_articles


def fetch_recent(days_back: int = 1) -> List[Dict]:
    """Lightweight daily refresh — last N days only."""
    return fetch_all(days_back=days_back)
