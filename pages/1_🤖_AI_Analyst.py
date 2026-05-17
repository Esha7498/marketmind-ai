"""
AI Analyst — LangChain-powered conversational agent page.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from src.config import LLM_PROVIDER, OPENAI_API_KEY, ANTHROPIC_API_KEY


# re-define locally to avoid circular import issues
def _article_count():
    from src.database import get_article_count
    return get_article_count()

st.set_page_config(page_title="AI Analyst · MarketMind", page_icon="🤖", layout="wide")
from src.styles import APP_CSS, top_navigation

st.markdown(APP_CSS, unsafe_allow_html=True)
top_navigation(active="AI Analyst")
st.title("🤖 AI Analyst")
st.caption("Ask anything about the news data — powered by a LangChain agent with SQL + RAG + ML tools")

# ─── API key check ────────────────────────────────────────────────────────────

def _has_llm_key():
    if LLM_PROVIDER == "anthropic":
        return bool(ANTHROPIC_API_KEY)
    return bool(OPENAI_API_KEY)

if not _has_llm_key():
    st.error(
        f"No LLM API key found for provider **{LLM_PROVIDER}**. "
        "Add it to your `.env` file and restart."
    )
    st.code(
        "OPENAI_API_KEY=sk-...\n# or\nANTHROPIC_API_KEY=sk-ant-...\nLLM_PROVIDER=anthropic",
        language="bash"
    )
    st.stop()

if _article_count() == 0:
    st.warning("Database is empty. Run `python scripts/bootstrap.py --fast` first.")
    st.stop()

# ─── Session state ────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"|"assistant", "content": str}

# ─── Sample questions ─────────────────────────────────────────────────────────

SAMPLE_QUESTIONS = [
    "What topics are trending most this week?",
    "Which organisations are mentioned most in business news?",
    "What's the sentiment trend in technology coverage?",
    "Forecast article volume for technology next week",
    "Which section had the most negative sentiment yesterday?",
    "Find articles about AI regulation",
]

st.subheader("Sample questions")
cols = st.columns(3)
for i, q in enumerate(SAMPLE_QUESTIONS):
    if cols[i % 3].button(q, key=f"sample_{i}", use_container_width=True):
        st.session_state.messages.append({"role": "user", "content": q})
        st.rerun()

st.divider()

# ─── Chat display ─────────────────────────────────────────────────────────────

chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# ─── Chat input ───────────────────────────────────────────────────────────────

user_input = st.chat_input("Ask about trends, entities, sentiment, forecasts ...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Analysing ..."):
            # Build history for agent
            history = []
            msgs    = st.session_state.messages[:-1]  # exclude current question
            for i in range(0, len(msgs) - 1, 2):
                if msgs[i]["role"] == "user" and msgs[i+1]["role"] == "assistant":
                    history.append((msgs[i]["content"], msgs[i+1]["content"]))

            try:
                from src.agent import get_agent
                agent    = get_agent()
                response = agent.ask(user_input, history=history)
            except Exception as e:
                response = f"⚠️ Agent error: {e}\n\nCheck your API key and that bootstrap has been run."

        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

# ─── Clear history ────────────────────────────────────────────────────────────

if st.session_state.messages:
    st.sidebar.divider()
    if st.sidebar.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ─── Agent info ───────────────────────────────────────────────────────────────

with st.sidebar:
    st.subheader("Agent tools")
    st.markdown("""
**query_database**
Runs SQL on articles, sentiments, entities, daily_stats

**search_articles**
Semantic search via ChromaDB embeddings

**get_forecast**
7-day XGBoost prediction for any section
""")
    provider_label = "OpenAI GPT-4o-mini" if LLM_PROVIDER == "openai" else "Anthropic Claude Haiku"
    st.caption(f"LLM: {provider_label}")
