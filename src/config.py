"""
Central configuration for MarketMind AI.
All paths, API settings, and model names live here.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data"
DB_PATH    = DATA_DIR / "marketmind.db"
CHROMA_DIR = DATA_DIR / "chroma"
MODELS_DIR = DATA_DIR / "models"

for _d in [DATA_DIR, CHROMA_DIR, MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Guardian API ─────────────────────────────────────────────────────────────
GUARDIAN_API_KEY  = os.getenv("GUARDIAN_API_KEY", "test")
GUARDIAN_BASE_URL = "https://content.guardianapis.com/search"
GUARDIAN_SECTIONS = [
    "business", "technology", "world", "science",
    "politics", "environment"
]
ARTICLES_PER_PAGE = 50   # max 200 per request
DAYS_HISTORY      = 45   # how far back to fetch on bootstrap

# ─── NLP Models ───────────────────────────────────────────────────────────────
SENTIMENT_MODEL  = "ProsusAI/finbert"        # financial/news sentiment
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"        # fast, high-quality embeddings
SPACY_MODEL      = "en_core_web_sm"           # NER
NLP_BATCH_SIZE   = 16                         # articles per batch

# ─── ChromaDB ─────────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "news_articles"

# ─── LLM / Agent ─────────────────────────────────────────────────────────────
LLM_PROVIDER         = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL_OPENAI     = "gpt-4o-mini"
LLM_MODEL_ANTHROPIC  = "claude-3-haiku-20240307"

# ─── ML Forecaster ────────────────────────────────────────────────────────────
FORECAST_HORIZON  = 7     # days ahead to predict
MIN_TRAIN_DAYS    = 21    # minimum data needed before training
