import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.styles import (
    ACCENT_COLORS,
    APP_CSS,
    COLORS,
    SECTION_COLORS,
    apply_theme,
    article_card,
    chart_header,
    empty_state,
    insight_card,
    metric_card,
    page_header,
    sidebar_brand,
    sidebar_label,
    sidebar_stack,
)

st.markdown(APP_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_stats():
    from src.database import get_daily_stats_df

    df = get_daily_stats_df()
    if df.empty:
        return df

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["net_sentiment"] = df["avg_positive"] - df["avg_negative"]
    return df


@st.cache_data(ttl=300)
def load_entities(label="ORG", top_n=12, days=7):
    from src.database import get_top_entities

    return get_top_entities(label=label, top_n=top_n, days=days)


@st.cache_data(ttl=300)
def load_recent(days=3):
    from src.database import get_recent_articles

    return get_recent_articles(days=days)


@st.cache_data(ttl=60)
def n_total():
    from src.database import get_article_count

    return get_article_count()


from src.database import init_db

init_db()
total = n_total()


# -----------------------------------------------------------------------------
# Sidebar filters
# -----------------------------------------------------------------------------
SECTIONS = ["business", "technology", "world", "science", "politics", "environment"]

with st.sidebar:
    sidebar_brand(total)

    sidebar_label("Sections")
    selected = st.multiselect(
        "Sections",
        SECTIONS,
        default=SECTIONS,
        label_visibility="collapsed",
        help="Choose which Guardian news sections should be included.",
    )

    sidebar_label("History window")
    days_back = st.slider(
        "History window",
        7,
        45,
        30,
        label_visibility="collapsed",
        help="How many recent days should be used in the charts.",
    )

    st.markdown(
        f"""
<div class="mm-sidebar-note">
  Showing the last <b>{days_back}</b> days
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:.6rem;'></div>", unsafe_allow_html=True)

    if st.button("⟳ Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    sidebar_stack(
        [
            "Guardian API",
            "FinBERT sentiment",
            "spaCy entity extraction",
            "XGBoost forecasting",
            "ChromaDB retrieval",
        ]
    )


# -----------------------------------------------------------------------------
# Empty database state
# -----------------------------------------------------------------------------
if total == 0:
    _, mid, _ = st.columns([1, 1.45, 1])
    with mid:
        st.markdown("<div style='height:3rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            empty_state(
                title="No articles indexed yet",
                body="Run the bootstrap script to fetch articles, process NLP signals, and train the forecasting models.",
                command="python scripts/bootstrap.py --fast",
                icon="🚀",
            )
    st.stop()


# -----------------------------------------------------------------------------
# Filtered data
# -----------------------------------------------------------------------------
df = load_stats()

if not df.empty:
    if selected:
        df = df[df["section"].isin(selected)].copy()
    else:
        df = df.iloc[0:0].copy()

    if not df.empty:
        cutoff = df["date"].max() - timedelta(days=days_back)
        df = df[df["date"] >= cutoff].copy()


def readable_today():
    today = datetime.now()
    return today.strftime("%A, %B %d, %Y").replace(" 0", " ")


def get_dashboard_metrics(data):
    if data.empty:
        return {
            "articles_today": 0,
            "article_delta": 0,
            "net_sentiment": 0.0,
            "sentiment_delta": 0.0,
            "leading_section": "—",
            "positive_tone": 0.0,
        }

    max_date = data["date"].max()
    today_df = data[data["date"] == max_date]
    yesterday_df = data[data["date"] == max_date - timedelta(days=1)]

    articles_today = int(today_df["article_count"].sum())
    articles_yesterday = int(yesterday_df["article_count"].sum()) if not yesterday_df.empty else 0
    article_delta = articles_today - articles_yesterday

    net_sentiment = float(data["net_sentiment"].mean())
    prev_sentiment = float(yesterday_df["net_sentiment"].mean()) if not yesterday_df.empty else 0.0
    sentiment_delta = net_sentiment - prev_sentiment

    leading_section = data.groupby("section")["article_count"].sum().idxmax()
    positive_tone = float(data["avg_positive"].mean() * 100)

    return {
        "articles_today": articles_today,
        "article_delta": article_delta,
        "net_sentiment": net_sentiment,
        "sentiment_delta": sentiment_delta,
        "leading_section": leading_section,
        "positive_tone": positive_tone,
    }


def make_simple_forecast(data, days=7):
    if data.empty:
        return pd.DataFrame()

    daily = data.groupby("date", as_index=False)["article_count"].sum()
    daily = daily.sort_values("date")

    if len(daily) < 3:
        return pd.DataFrame()

    x = np.arange(len(daily))
    y = daily["article_count"].values

    slope, intercept = np.polyfit(x, y, 1)

    future_dates = pd.date_range(
        daily["date"].max() + timedelta(days=1),
        periods=days,
        freq="D",
    )

    future_x = np.arange(len(daily), len(daily) + days)
    predicted = slope * future_x + intercept
    predicted = np.maximum(predicted, 0)

    forecast = pd.DataFrame(
        {
            "date": future_dates,
            "forecast_articles": predicted.round().astype(int),
        }
    )

    return forecast


metrics = get_dashboard_metrics(df)


# -----------------------------------------------------------------------------
# Main in-page navigation tabs
# -----------------------------------------------------------------------------
main_tab, analyst_tab, forecast_tab = st.tabs(
    [
        "🏠  App",
        "🤖  AI Analyst",
        "📈  Forecasts",
    ]
)


# =============================================================================
# TAB 1: APP
# =============================================================================
with main_tab:
    page_header(
        title="News Intelligence Dashboard",
        subtitle=(
            f"{readable_today()} · {len(selected)} active sections · last {days_back} days. "
            "Monitor article volume, sentiment movement, named entities, and the latest feed from one executive view."
        ),
        eyebrow="MarketMind AI",
        status="Live pipeline",
    )

    m1, m2, m3, m4 = st.columns(4, gap="medium")

    metric_card(
        m1,
        "Articles today",
        f"{metrics['articles_today']:,}",
        delta=f"{abs(metrics['article_delta']):,}",
        delta_good=metrics["article_delta"] >= 0,
        accent=ACCENT_COLORS["blue"],
        icon="📰",
    )

    metric_card(
        m2,
        "Net sentiment",
        f"{metrics['net_sentiment']:+.3f}",
        delta=f"{abs(metrics['sentiment_delta']):.3f}",
        delta_good=metrics["sentiment_delta"] >= 0,
        accent=ACCENT_COLORS["green"],
        icon="↗",
    )

    metric_card(
        m3,
        "Leading section",
        metrics["leading_section"].capitalize() if metrics["leading_section"] != "—" else "—",
        caption="Highest total coverage",
        accent=ACCENT_COLORS["purple"],
        icon="🏆",
    )

    metric_card(
        m4,
        "Positive tone",
        f"{metrics['positive_tone']:.1f}%",
        caption="Average positive score",
        accent=ACCENT_COLORS["amber"],
        icon="☀️",
    )

    st.markdown("<div style='height:.65rem;'></div>", unsafe_allow_html=True)

    volume_tab, sentiment_tab, entity_tab = st.tabs(
        [
            "📈 Volume Trends",
            "🌡️ Sentiment Intelligence",
            "🔍 Entities & Live Feed",
        ]
    )

    with volume_tab:
        if df.empty:
            st.info("No data for the selected filters.")
        else:
            col_a, col_b = st.columns([3, 2], gap="medium")

            with col_a:
                with st.container(border=True):
                    chart_header(
                        "Daily article volume",
                        "Articles published per section over the selected history window.",
                        right=f"{days_back} days",
                    )

                    fig = px.line(
                        df,
                        x="date",
                        y="article_count",
                        color="section",
                        color_discrete_map=SECTION_COLORS,
                        markers=True,
                    )

                    fig.update_traces(line_width=2.6, marker_size=6)
                    fig.update_layout(xaxis_title=None, yaxis_title="Articles")

                    apply_theme(fig, height=365)
                    st.plotly_chart(fig, use_container_width=True)

            with col_b:
                with st.container(border=True):
                    chart_header(
                        "Total by section",
                        "Coverage mix across selected sections.",
                        right="ranked",
                    )

                    sec_tot = (
                        df.groupby("section", as_index=False)["article_count"]
                        .sum()
                        .sort_values("article_count", ascending=True)
                    )

                    fig2 = go.Figure(
                        go.Bar(
                            x=sec_tot["article_count"],
                            y=sec_tot["section"],
                            orientation="h",
                            marker=dict(
                                color=[
                                    SECTION_COLORS.get(s, COLORS[i % len(COLORS)])
                                    for i, s in enumerate(sec_tot["section"])
                                ],
                                line_width=0,
                            ),
                            text=sec_tot["article_count"],
                            textposition="outside",
                            textfont=dict(size=11, color="#475569"),
                            hovertemplate="<b>%{y}</b><br>%{x} articles<extra></extra>",
                        )
                    )

                    fig2.update_layout(xaxis_title=None, yaxis_title=None)
                    apply_theme(fig2, height=365, legend=False)
                    st.plotly_chart(fig2, use_container_width=True)

            with st.container(border=True):
                chart_header(
                    "Total daily volume",
                    "Combined article output across all selected sections.",
                    right="combined",
                )

                daily = df.groupby("date", as_index=False)["article_count"].sum()

                fig3 = go.Figure(
                    go.Scatter(
                        x=daily["date"],
                        y=daily["article_count"],
                        fill="tozeroy",
                        mode="lines+markers",
                        line=dict(color="#2563EB", width=3),
                        marker=dict(size=6, color="#2563EB"),
                        fillcolor="rgba(37,99,235,0.10)",
                        hovertemplate="%{x|%b %d}: <b>%{y}</b> articles<extra></extra>",
                    )
                )

                fig3.update_layout(xaxis_title=None, yaxis_title="Articles")
                apply_theme(fig3, height=245, legend=False)
                st.plotly_chart(fig3, use_container_width=True)

    with sentiment_tab:
        if df.empty:
            st.info("No sentiment data available for the selected filters.")
        else:
            col_a, col_b = st.columns(2, gap="medium")

            with col_a:
                with st.container(border=True):
                    chart_header(
                        "Sentiment trend",
                        "Net score by section, calculated as positive minus negative.",
                        right="net score",
                    )

                    fig4 = px.line(
                        df,
                        x="date",
                        y="net_sentiment",
                        color="section",
                        color_discrete_map=SECTION_COLORS,
                        markers=True,
                    )

                    fig4.add_hline(
                        y=0,
                        line_dash="dot",
                        line_color="#CBD5E1",
                        line_width=1.5,
                    )

                    fig4.update_traces(line_width=2.4, marker_size=5)
                    fig4.update_layout(xaxis_title=None, yaxis_title="Net sentiment")

                    apply_theme(fig4, height=365)
                    st.plotly_chart(fig4, use_container_width=True)

            with col_b:
                with st.container(border=True):
                    chart_header(
                        "Section comparison",
                        "Average net sentiment over the latest seven days.",
                        right="last 7 days",
                    )

                    last_7 = df[df["date"] >= df["date"].max() - timedelta(days=7)]

                    section_sentiment = (
                        last_7.groupby("section", as_index=False)["net_sentiment"]
                        .mean()
                        .sort_values("net_sentiment")
                    )

                    fig5 = go.Figure(
                        go.Bar(
                            x=section_sentiment["net_sentiment"],
                            y=section_sentiment["section"],
                            orientation="h",
                            marker=dict(
                                color=[
                                    "#EF4444" if v < 0 else "#10B981"
                                    for v in section_sentiment["net_sentiment"]
                                ],
                                line_width=0,
                            ),
                            text=[f"{v:+.3f}" for v in section_sentiment["net_sentiment"]],
                            textposition="outside",
                            textfont=dict(size=11, color="#475569"),
                            hovertemplate="<b>%{y}</b><br>Net sentiment: %{x:+.3f}<extra></extra>",
                        )
                    )

                    fig5.add_vline(
                        x=0,
                        line_width=1.5,
                        line_color="#CBD5E1",
                        line_dash="dot",
                    )

                    fig5.update_layout(xaxis_title="Net sentiment", yaxis_title=None)
                    apply_theme(fig5, height=365, legend=False)
                    st.plotly_chart(fig5, use_container_width=True)

            with st.container(border=True):
                chart_header(
                    "Positive vs negative tone",
                    "Rolling daily average across all selected sections.",
                    right="tone split",
                )

                tone = df.groupby("date", as_index=False)[["avg_positive", "avg_negative"]].mean()

                fig6 = go.Figure()

                fig6.add_trace(
                    go.Scatter(
                        x=tone["date"],
                        y=tone["avg_positive"],
                        fill="tozeroy",
                        mode="lines",
                        name="Positive",
                        line=dict(color="#10B981", width=2.8),
                        fillcolor="rgba(16,185,129,0.10)",
                        hovertemplate="%{x|%b %d}: <b>%{y:.3f}</b><extra>Positive</extra>",
                    )
                )

                fig6.add_trace(
                    go.Scatter(
                        x=tone["date"],
                        y=tone["avg_negative"],
                        fill="tozeroy",
                        mode="lines",
                        name="Negative",
                        line=dict(color="#EF4444", width=2.8),
                        fillcolor="rgba(239,68,68,0.09)",
                        hovertemplate="%{x|%b %d}: <b>%{y:.3f}</b><extra>Negative</extra>",
                    )
                )

                fig6.update_layout(xaxis_title=None, yaxis_title="Average score")
                apply_theme(fig6, height=260)
                st.plotly_chart(fig6, use_container_width=True)

    with entity_tab:
        col_e, col_f = st.columns([1, 1], gap="medium")

        with col_e:
            with st.container(border=True):
                chart_header(
                    "Named entities",
                    "Most mentioned people, places, and organizations in recent coverage.",
                    right="NER",
                )

                control_a, control_b = st.columns(2)

                ent_label = control_a.selectbox(
                    "Entity type",
                    ["ORG", "PERSON", "GPE"],
                    label_visibility="collapsed",
                    key="entity_type",
                )

                ent_days = control_b.selectbox(
                    "Entity period",
                    [7, 14, 30],
                    label_visibility="collapsed",
                    key="entity_period",
                )

                df_ent = load_entities(label=ent_label, days=ent_days)

                if df_ent.empty:
                    st.info("No entity data yet — run bootstrap to populate NER results.")
                else:
                    top_entities = df_ent.head(12).sort_values("mentions", ascending=True)

                    fig7 = go.Figure(
                        go.Bar(
                            x=top_entities["mentions"],
                            y=top_entities["text"],
                            orientation="h",
                            marker=dict(
                                color=top_entities["mentions"],
                                colorscale=[
                                    [0, "#DBEAFE"],
                                    [0.55, "#60A5FA"],
                                    [1, "#1D4ED8"],
                                ],
                                line_width=0,
                            ),
                            text=top_entities["mentions"],
                            textposition="outside",
                            textfont=dict(size=11, color="#475569"),
                            hovertemplate="<b>%{y}</b><br>%{x} mentions<extra></extra>",
                        )
                    )

                    fig7.update_layout(
                        xaxis_title="Mentions",
                        yaxis_title=None,
                        margin=dict(l=12, r=46, t=16, b=12),
                    )

                    apply_theme(fig7, height=430, legend=False)
                    st.plotly_chart(fig7, use_container_width=True)

        with col_f:
            with st.container(border=True):
                chart_header(
                    "Latest articles",
                    "Recent items from the last 72 hours with sentiment labels.",
                    right="feed",
                )

                df_rec = load_recent(days=3)

                if df_rec.empty:
                    st.info("No recent articles found.")
                else:
                    for _, row in df_rec.head(14).iterrows():
                        article_card(
                            title=row.get("title", "Untitled"),
                            url=row.get("url", "#"),
                            section=row.get("section", "—"),
                            published_at=row.get("published_at", ""),
                            sentiment=row.get("sentiment", "neutral"),
                        )


# =============================================================================
# TAB 2: AI ANALYST
# =============================================================================
# =============================================================================
# TAB 2: AI ANALYST
# =============================================================================
with analyst_tab:
    page_header(
        title="AI Analyst",
        subtitle="Ask anything about the news data. The agent queries SQL, searches embeddings, and runs forecasts automatically.",
        eyebrow="MarketMind AI",
        status="Agent ready",
    )

    from src.config import LLM_PROVIDER, OPENAI_API_KEY, ANTHROPIC_API_KEY

    def _has_key():
        return bool(ANTHROPIC_API_KEY if LLM_PROVIDER == "anthropic" else OPENAI_API_KEY)

    if not _has_key():
        st.error(f"No API key found for **{LLM_PROVIDER}**. Add it to your `.env` file and restart.")
    elif df.empty:
        st.warning("No data loaded. Run `python scripts/bootstrap.py --fast` first.")
    else:
        # ── Stats row ────────────────────────────────────────────────────────
        a1, a2, a3 = st.columns(3, gap="medium")

        total_articles = int(df["article_count"].sum())
        avg_sentiment  = float(df["net_sentiment"].mean())
        busiest_day    = df.groupby("date")["article_count"].sum().idxmax().strftime("%b %d")

        insight_card(a1, "Coverage volume", f"{total_articles:,}",
                     "Total articles in selected window.", accent=ACCENT_COLORS["blue"], icon="📰")
        insight_card(a2, "Average sentiment", f"{avg_sentiment:+.3f}",
                     "Mean net sentiment across sections.",
                     accent=ACCENT_COLORS["green"] if avg_sentiment >= 0 else ACCENT_COLORS["red"],
                     icon="🌡️")
        insight_card(a3, "Busiest day", busiest_day,
                     "Highest article volume in period.", accent=ACCENT_COLORS["purple"], icon="📌")

        st.markdown("<div style='height:.7rem;'></div>", unsafe_allow_html=True)

        # ── Sample questions ─────────────────────────────────────────────────
        SAMPLES = [
            "What topics are trending this week?",
            "Top organisations in technology news?",
            "Which section had the most negative sentiment?",
            "Forecast business section next week",
            "Find articles about AI regulation",
            "What changed in sentiment this week?",
        ]

        st.markdown("""
<div style="font-size:.78rem;font-weight:850;color:#94A3B8;text-transform:uppercase;
            letter-spacing:.10em;margin-bottom:.6rem;">Try asking</div>
""", unsafe_allow_html=True)

        q_cols = st.columns(3, gap="small")
        for i, q in enumerate(SAMPLES):
            if q_cols[i % 3].button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.setdefault("mm_messages", [])
                st.session_state.mm_messages.append({"role": "user", "content": q})
                st.rerun()

        st.markdown("<div style='height:.5rem;'></div>", unsafe_allow_html=True)

        # ── Chat history ─────────────────────────────────────────────────────
        if "mm_messages" not in st.session_state:
            st.session_state.mm_messages = []

        if st.session_state.mm_messages:
            with st.container(border=True):
                chart_header("Conversation", "Agent responses grounded in your live news database.")

                for msg in st.session_state.mm_messages:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            col_clear, _ = st.columns([1, 5])
            if col_clear.button("🗑️  Clear chat", key="clear_chat"):
                st.session_state.mm_messages = []
                st.rerun()

        # ── Input ────────────────────────────────────────────────────────────
        user_input = st.chat_input("Ask about trends, entities, sentiment, forecasts …")

        if user_input:
            st.session_state.mm_messages.append({"role": "user", "content": user_input})

            with st.spinner("Agent is thinking …"):
                history = []
                msgs = st.session_state.mm_messages[:-1]
                for i in range(0, len(msgs) - 1, 2):
                    if msgs[i]["role"] == "user" and msgs[i+1]["role"] == "assistant":
                        history.append((msgs[i]["content"], msgs[i+1]["content"]))
                try:
                    from src.agent import get_agent
                    response = get_agent().ask(user_input, history=history)
                except Exception as e:
                    response = f"⚠️ Agent error: {e}"

            st.session_state.mm_messages.append({"role": "assistant", "content": response})
            st.rerun()

# =============================================================================
# TAB 3: FORECASTS
# =============================================================================
with forecast_tab:
    page_header(
        title="Forecasts",
        subtitle=(
            "Review short-term article volume projections based on recent coverage patterns. "
            "This view helps users understand where news activity may be heading next."
        ),
        eyebrow="MarketMind AI",
        status="Forecast view",
    )

    if df.empty:
        st.info("No data available for forecasting.")
    else:
        forecast_df = make_simple_forecast(df, days=7)

        if forecast_df.empty:
            st.info("Not enough historical data to create a forecast.")
        else:
            recent_daily = df.groupby("date", as_index=False)["article_count"].sum()
            recent_daily = recent_daily.sort_values("date")

            next_day_forecast = int(forecast_df.iloc[0]["forecast_articles"])
            seven_day_total = int(forecast_df["forecast_articles"].sum())
            recent_average = float(recent_daily.tail(7)["article_count"].mean())

            f1, f2, f3 = st.columns(3, gap="medium")

            metric_card(
                f1,
                "Next day forecast",
                f"{next_day_forecast:,}",
                caption="Projected articles tomorrow",
                accent=ACCENT_COLORS["blue"],
                icon="📅",
            )

            metric_card(
                f2,
                "7-day forecast",
                f"{seven_day_total:,}",
                caption="Projected total volume",
                accent=ACCENT_COLORS["purple"],
                icon="📈",
            )

            metric_card(
                f3,
                "Recent daily avg",
                f"{recent_average:.1f}",
                caption="Trailing 7-day average",
                accent=ACCENT_COLORS["green"],
                icon="📊",
            )

            st.markdown("<div style='height:.7rem;'></div>", unsafe_allow_html=True)

            with st.container(border=True):
                chart_header(
                    "Article volume forecast",
                    "Historical article volume with a simple seven-day projection.",
                    right="next 7 days",
                )

                actual = recent_daily.rename(columns={"article_count": "value"})
                actual["type"] = "Actual"

                forecast_plot = forecast_df.rename(columns={"forecast_articles": "value"})
                forecast_plot["type"] = "Forecast"

                combined = pd.concat(
                    [
                        actual[["date", "value", "type"]],
                        forecast_plot[["date", "value", "type"]],
                    ],
                    ignore_index=True,
                )

                fig8 = px.line(
                    combined,
                    x="date",
                    y="value",
                    color="type",
                    markers=True,
                    color_discrete_map={
                        "Actual": "#2563EB",
                        "Forecast": "#F59E0B",
                    },
                )

                fig8.update_traces(line_width=2.8, marker_size=6)
                fig8.update_layout(xaxis_title=None, yaxis_title="Articles")

                apply_theme(fig8, height=390)
                st.plotly_chart(fig8, use_container_width=True)

            col_l, col_r = st.columns([1, 1], gap="medium")

            with col_l:
                with st.container(border=True):
                    chart_header(
                        "Forecast table",
                        "Projected article counts by day.",
                        right="daily",
                    )

                    display_forecast = forecast_df.copy()
                    display_forecast["date"] = display_forecast["date"].dt.strftime("%b %d, %Y")
                    display_forecast = display_forecast.rename(
                        columns={
                            "date": "Date",
                            "forecast_articles": "Forecast Articles",
                        }
                    )

                    st.dataframe(
                        display_forecast,
                        use_container_width=True,
                        hide_index=True,
                    )

            with col_r:
                with st.container(border=True):
                    chart_header(
                        "Forecast note",
                        "How to interpret this view.",
                        right="method",
                    )

                    st.markdown(
                        """
<div class="mm-brief">
  <p><b>Purpose:</b> This forecast gives a quick directional estimate of near-term coverage volume.</p>
  <p><b>Method:</b> The current version uses recent historical article counts to create a lightweight seven-day projection.</p>
  <p><b>Best use:</b> Treat this as a monitoring signal, not a final production forecast.</p>
</div>
""",
                        unsafe_allow_html=True,
                    )