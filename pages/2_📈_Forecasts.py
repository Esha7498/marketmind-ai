"""
Forecasts — XGBoost predictions + SHAP explanations + anomaly detection.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.config import GUARDIAN_SECTIONS

st.set_page_config(page_title="Forecasts · MarketMind", page_icon="📈", layout="wide")
from src.styles import APP_CSS, top_navigation

st.markdown(APP_CSS, unsafe_allow_html=True)
top_navigation(active="Forecasts")
st.title("📈 ML Forecasts & Anomaly Detection")
st.caption("XGBoost time-series forecasting · SHAP explainability · Isolation Forest anomalies")

# ─── Check data ───────────────────────────────────────────────────────────────

from src.database import get_article_count
if get_article_count() == 0:
    st.warning("Database is empty. Run `python scripts/bootstrap.py --fast` first.")
    st.stop()

# ─── Section selector ─────────────────────────────────────────────────────────

selected = st.selectbox(
    "Select a news section",
    GUARDIAN_SECTIONS,
    index=0,
)

# ─── Forecast ─────────────────────────────────────────────────────────────────

@st.cache_data(ttl=600, show_spinner="Running forecast ...")
def get_forecast(section):
    from src.forecaster import forecast_section
    return forecast_section(section)

result = get_forecast(selected)

if "error" in result:
    st.warning(result["error"])
    st.info("Train forecasting models by running: `python scripts/bootstrap.py`")
    st.stop()

# ─── Metric row ───────────────────────────────────────────────────────────────

c1, c2, c3, c4 = st.columns(4)
c1.metric("Section",     result["section"].capitalize())
c2.metric("MAPE",        f"{result['mape']}%",   help="Mean Absolute Percentage Error")
c3.metric("R²",          f"{result['r2']}",      help="Coefficient of Determination")
c4.metric("Forecast horizon", "7 days")

st.divider()

# ─── Forecast chart ───────────────────────────────────────────────────────────

col_left, col_right = st.columns([3, 1])

with col_left:
    fig = go.Figure()

    # Historical actuals
    fig.add_trace(go.Scatter(
        x     = result["hist_dates"],
        y     = result["hist_counts"],
        mode  = "lines+markers",
        name  = "Actual",
        line  = dict(color="#4F8BF9", width=2),
        marker= dict(size=6),
    ))

    # Forecast
    # Connect last actual → first forecast for continuity
    bridge_x = [result["hist_dates"][-1], result["pred_dates"][0]]
    bridge_y = [result["hist_counts"][-1], result["pred_counts"][0]]

    fig.add_trace(go.Scatter(
        x    = bridge_x,
        y    = bridge_y,
        mode = "lines",
        line = dict(color="#F4A261", width=2, dash="dot"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x     = result["pred_dates"],
        y     = result["pred_counts"],
        mode  = "lines+markers",
        name  = "Forecast",
        line  = dict(color="#F4A261", width=2, dash="dot"),
        marker= dict(size=7, symbol="diamond"),
    ))

    # Shading for forecast zone
    fig.add_vrect(
        x0=result["pred_dates"][0], x1=result["pred_dates"][-1],
        fillcolor="orange", opacity=0.05,
        line_width=0,
        annotation_text="Forecast zone",
        annotation_position="top left",
    )

    fig.update_layout(
        title   = f"Daily article volume — {selected.capitalize()} section",
        xaxis_title = "Date",
        yaxis_title = "Articles / day",
        height  = 400,
        legend  = dict(orientation="h", y=-0.15),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Predicted counts")
    pred_df = pd.DataFrame({
        "Date":       result["pred_dates"],
        "Predicted":  result["pred_counts"],
    })
    st.dataframe(pred_df, hide_index=True, use_container_width=True)

st.divider()

# ─── SHAP explanation ─────────────────────────────────────────────────────────

st.subheader("What's driving this forecast? (SHAP)")
st.caption("SHAP waterfall chart shows feature contributions to the last prediction.")

@st.cache_data(ttl=600, show_spinner="Computing SHAP values ...")
def get_shap(section):
    from src.forecaster import get_shap_values
    return get_shap_values(section)

explainer, X_last = get_shap(selected)

if explainer is None:
    st.info("SHAP not available — model not trained for this section.")
else:
    shap_values = explainer(X_last)

    fig_shap, ax = plt.subplots(figsize=(9, 4))
    shap.plots.waterfall(shap_values[0], max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig_shap, use_container_width=True)
    plt.close()

    # Feature importance bar
    st.caption("Overall feature importance (mean |SHAP|)")
    importance = pd.DataFrame({
        "Feature":   X_last.columns.tolist(),
        "Importance": abs(shap_values.values[0]),
    }).sort_values("Importance", ascending=True)

    fig_imp = go.Figure(go.Bar(
        x=importance["Importance"],
        y=importance["Feature"],
        orientation="h",
        marker_color="#4F8BF9",
    ))
    fig_imp.update_layout(height=320, margin=dict(l=0, r=0, t=20, b=0),
                          xaxis_title="Mean |SHAP|")
    st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# ─── Anomaly detection ────────────────────────────────────────────────────────

st.subheader("Anomaly detection")
st.caption("Isolation Forest flags unusual days across all sections.")

@st.cache_data(ttl=300, show_spinner="Running anomaly detection ...")
def get_anomalies():
    from src.forecaster import detect_anomalies
    return detect_anomalies(days_back=14)

anomalies = get_anomalies()

if anomalies.empty:
    st.success("✅ No anomalies detected in the last 14 days.")
else:
    st.warning(f"⚠️ {len(anomalies)} anomalous day(s) detected:")
    st.dataframe(
        anomalies[["date","section","article_count"]].rename(
            columns={"article_count": "Articles that day"}
        ),
        hide_index=True,
        use_container_width=True,
    )
