# MarketMind AI

**Real-time news intelligence platform** — end-to-end ML pipeline with NLP enrichment, XGBoost forecasting, SHAP explainability, and a conversational AI analyst.

> Built by Emily Terry as a data science portfolio project.

---

## What it does

| Layer | Description |
|-------|-------------|
| **Data ingestion** | Pulls live articles from The Guardian API (free, no Kaggle) |
| **ETL pipeline** | Cleans raw JSON, engineers features, persists to SQLite |
| **NLP** | Named entity recognition (spaCy), sentiment analysis (FinBERT), sentence embeddings |
| **ML** | XGBoost time-series forecasting per section + SHAP waterfall explanations |
| **RAG** | Semantic article search via ChromaDB + sentence-transformers |
| **AI Agent** | LangChain agent with SQL, RAG, and forecast tools — answers natural language questions |
| **Frontend** | 3-tab Streamlit app: Dashboard · AI Analyst · Forecasts |

---

## Tech stack

`Python` · `pandas` · `spaCy` · `FinBERT` · `sentence-transformers` · `XGBoost` · `SHAP` · `ChromaDB` · `LangChain` · `Streamlit` · `Plotly` · `Docker`

---

## Quick start

### 1. Get free API keys

| Key | Where |
|-----|-------|
| Guardian API | https://open-platform.theguardian.com/access/ (instant, free) |
| OpenAI | https://platform.openai.com (or use Anthropic below) |
| Anthropic | https://console.anthropic.com |

### 2. Clone & configure

```bash
git clone https://github.com/yourusername/marketmind-ai.git
cd marketmind-ai
cp .env.example .env
# Edit .env with your API keys
```

### 3. Install dependencies

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Bootstrap data (run once)

```bash
# Fast mode (~5 min, uses TextBlob sentiment):
python scripts/bootstrap.py --fast

# Full mode (~20 min, uses FinBERT — more accurate):
python scripts/bootstrap.py
```

### 5. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501

---

## Docker (recommended for deployment)

```bash
# Build and run
docker-compose up --build

# Bootstrap inside container (first time only)
docker-compose exec marketmind python scripts/bootstrap.py --fast
```

---

## Deploy to HuggingFace Spaces (free)

1. Create a new Space at https://huggingface.co/spaces
2. Select "Streamlit" as the SDK
3. Push this repo to the Space
4. Add your API keys as Space Secrets (Settings → Variables and secrets)
5. Run bootstrap via the Space terminal

---

## Project structure

```
marketmind-ai/
├── app.py                    ← Streamlit Dashboard (entry point)
├── pages/
│   ├── 1_🤖_AI_Analyst.py   ← LangChain conversational agent
│   └── 2_📈_Forecasts.py    ← XGBoost + SHAP + anomalies
├── src/
│   ├── config.py             ← All settings in one place
│   ├── database.py           ← SQLite schema & query helpers
│   ├── ingestion.py          ← Guardian API client
│   ├── pipeline.py           ← ETL: clean, dedupe, persist
│   ├── nlp_processor.py      ← spaCy NER + FinBERT + embeddings
│   ├── forecaster.py         ← XGBoost + SHAP + anomaly detection
│   ├── vector_store.py       ← ChromaDB wrapper
│   └── agent.py              ← LangChain agent + 3 tools
├── scripts/
│   └── bootstrap.py          ← One-time data + model setup
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Sample agent questions

- *"What topics are trending most this week?"*
- *"Which organisations appear most in technology news?"*
- *"What's the sentiment trend in politics coverage?"*
- *"Forecast article volume for business next week"*
- *"Find articles about central bank interest rates"*
- *"Which section had the most negative sentiment yesterday?"*

---

## Refresh data daily

Add a cron job or schedule a pipeline run:

```bash
# Fetch yesterday's articles and reprocess
python -c "
from src.ingestion import fetch_recent
from src.pipeline import run_pipeline, recompute_daily_stats
from src.nlp_processor import process_unprocessed
from src.forecaster import train_all

articles = fetch_recent(days_back=2)
run_pipeline(articles)
process_unprocessed()
recompute_daily_stats()
train_all()
print('Daily refresh complete.')
"
```

---

## License

MIT
