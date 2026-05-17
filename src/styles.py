"""Professional Streamlit design system for MarketMind AI."""

from html import escape
from typing import Optional

import streamlit as st


# -----------------------------------------------------------------------------
# Brand tokens
# -----------------------------------------------------------------------------
COLORS = [
    "#2563EB",
    "#10B981",
    "#F59E0B",
    "#EF4444",
    "#8B5CF6",
    "#06B6D4",
    "#EC4899",
]

ACCENT_COLORS = {
    "blue": "#2563EB",
    "green": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "purple": "#8B5CF6",
    "slate": "#0F172A",
}

SECTION_COLORS = {
    "business": "#2563EB",
    "technology": "#8B5CF6",
    "world": "#06B6D4",
    "science": "#10B981",
    "politics": "#F59E0B",
    "environment": "#22C55E",
}


APP_CSS = """
<style>
:root {
    --bg: #F6F8FC;
    --surface: #FFFFFF;
    --surface-soft: #F8FAFC;
    --text: #0F172A;
    --muted: #64748B;
    --muted-light: #94A3B8;
    --border: #E2E8F0;
    --border-soft: #EEF2F7;
    --blue: #2563EB;
    --green: #10B981;
    --red: #EF4444;
    --amber: #F59E0B;
    --purple: #8B5CF6;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow-md: 0 12px 32px rgba(15, 23, 42, 0.08);
    --shadow-lg: 0 22px 60px rgba(15, 23, 42, 0.12);
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* Hide Streamlit's default multipage nav */
[data-testid="stSidebarNav"] {
    display: none !important;
}

html, body, [class*="css"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.12), transparent 32rem),
        radial-gradient(circle at 90% 15%, rgba(139, 92, 246, 0.10), transparent 28rem),
        linear-gradient(180deg, #F8FAFC 0%, #EFF4FA 100%) !important;
    color: var(--text);
}

.block-container {
    padding-top: 1.3rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at top left, rgba(59, 130, 246, 0.22), transparent 16rem),
        linear-gradient(180deg, #0B1120 0%, #0F172A 48%, #111827 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.18) !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.7rem;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stCaption {
    color: #CBD5E1 !important;
}

.mm-sidebar-note {
    font-size: .75rem;
    color: #94A3B8;
    margin-top: -.25rem;
}

.mm-sidebar-note b {
    color: #E2E8F0;
}

/* Sidebar inputs */
[data-testid="stSidebar"] .stMultiSelect [data-baseweb="select"] > div,
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 14px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04) !important;
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] {
    background: rgba(37, 99, 235, 0.22) !important;
    border: 1px solid rgba(96, 165, 250, 0.45) !important;
    color: #DBEAFE !important;
    border-radius: 999px !important;
    font-weight: 800 !important;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
    color: white !important;
    border: 1px solid rgba(147, 197, 253, 0.24) !important;
    box-shadow: 0 12px 24px rgba(37, 99, 235, 0.25) !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 16px 30px rgba(37, 99, 235, 0.34) !important;
}

/* Main tab navigation */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.82);
    padding: 0.48rem;
    border-radius: 20px;
    border: 1px solid rgba(226, 232, 240, 0.92);
    box-shadow: 0 14px 36px rgba(15, 23, 42, 0.08);
    backdrop-filter: blur(18px);
    margin-bottom: 1rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 15px;
    padding: 0.72rem 1.45rem;
    font-weight: 850;
    font-size: 0.88rem;
    color: #64748B;
    background: transparent;
    border: 0;
    transition: all 160ms ease;
}

.stTabs [data-baseweb="tab"]:hover {
    background: #EFF6FF;
    color: #1D4ED8;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 12px 24px rgba(37, 99, 235, 0.28) !important;
}

.stTabs [data-baseweb="tab-panel"] {
    padding-top: 0.8rem !important;
}

/* Cards and containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 22px !important;
    border: 1px solid rgba(226, 232, 240, 0.92) !important;
    background: rgba(255, 255, 255, 0.92) !important;
    box-shadow: var(--shadow-md) !important;
    overflow: hidden !important;
    backdrop-filter: blur(18px);
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: var(--shadow-lg) !important;
    transform: translateY(-1px);
    transition: all 180ms ease;
}

/* Inputs */
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stDateInput > div > div,
.stTextInput > div > div,
.stNumberInput > div > div {
    background: #FFFFFF !important;
    border-radius: 14px !important;
    border: 1px solid var(--border) !important;
    font-size: 0.84rem !important;
    box-shadow: var(--shadow-sm) !important;
}

.stMultiSelect [data-baseweb="tag"] {
    background: #EFF6FF !important;
    border: 1px solid #BFDBFE !important;
    color: #1D4ED8 !important;
    border-radius: 999px !important;
    font-weight: 800 !important;
}

.stButton > button {
    border-radius: 14px !important;
    font-weight: 800 !important;
    font-size: 0.86rem !important;
    border: 1px solid var(--border) !important;
    background: white !important;
    color: #334155 !important;
    transition: all 160ms ease !important;
    padding: 0.62rem 1rem !important;
    box-shadow: var(--shadow-sm) !important;
}

.stButton > button:hover {
    border-color: #93C5FD !important;
    color: #1D4ED8 !important;
    background: #EFF6FF !important;
    box-shadow: 0 0 0 4px rgba(37,99,235,0.10) !important;
    transform: translateY(-1px) !important;
}

.stDataFrame {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stAlert"] {
    border-radius: 16px !important;
    border: 1px solid var(--border) !important;
}

.mm-brief {
    padding: 1.1rem 1.2rem 1.2rem;
    color: #334155;
    font-size: .9rem;
    line-height: 1.65;
}

.mm-brief p {
    margin: 0 0 .85rem;
}

.mm-brief p:last-child {
    margin-bottom: 0;
}

.mm-answer-box {
    margin: 1rem 1.2rem 1.2rem;
    padding: 1rem;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
}

.mm-answer-title {
    font-size: .78rem;
    font-weight: 850;
    color: #0F172A;
    text-transform: uppercase;
    letter-spacing: .08em;
    margin-bottom: .45rem;
}

.mm-answer-body {
    font-size: .88rem;
    color: #475569;
    line-height: 1.55;
}

hr {
    border-top: 1px solid var(--border) !important;
    border-bottom: none !important;
}

a {
    color: #1D4ED8;
}
</style>
"""


# -----------------------------------------------------------------------------
# Plotly theme helper
# -----------------------------------------------------------------------------
def apply_theme(fig, height: int = 360, legend: bool = True):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FBFDFF",
        font=dict(
            family="Inter, system-ui, sans-serif",
            color="#334155",
            size=12,
        ),
        colorway=COLORS,
        margin=dict(l=12, r=16, t=16, b=12),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0,
            font_size=12,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
        showlegend=legend,
        hovermode="x unified",
        height=height,
        xaxis=dict(
            gridcolor="#EEF2F7",
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color="#64748B"),
            zeroline=False,
            title_font=dict(size=12, color="#64748B"),
        ),
        yaxis=dict(
            gridcolor="#EEF2F7",
            linecolor="#CBD5E1",
            tickfont=dict(size=11, color="#64748B"),
            zeroline=False,
            title_font=dict(size=12, color="#64748B"),
        ),
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#E2E8F0",
            font_size=12,
            font_color="#0F172A",
        ),
    )

    return fig


# -----------------------------------------------------------------------------
# Reusable UI components
# -----------------------------------------------------------------------------
def sidebar_brand(total_articles: int):
    html = f"""
<div style="padding:0.35rem 0 1.35rem;">
<div style="display:flex;align-items:center;gap:0.85rem;">
<div style="width:44px;height:44px;border-radius:16px;background:linear-gradient(135deg,#2563EB 0%,#7C3AED 100%);display:flex;align-items:center;justify-content:center;box-shadow:0 14px 30px rgba(37,99,235,.36);font-size:22px;">📊</div>
<div>
<div style="font-size:1.08rem;font-weight:850;color:#F8FAFC;letter-spacing:-.04em;">MarketMind AI</div>
<div style="font-size:.72rem;color:#93C5FD;margin-top:2px;">News Intelligence Suite</div>
</div>
</div>
<div style="margin-top:1.1rem;padding:.78rem .9rem;border-radius:18px;background:rgba(255,255,255,.06);border:1px solid rgba(148,163,184,.18);box-shadow:inset 0 1px 0 rgba(255,255,255,.04);">
<div style="font-size:.64rem;color:#94A3B8;text-transform:uppercase;letter-spacing:.11em;font-weight:850;">Database</div>
<div style="font-size:1.65rem;font-weight:850;color:#FFFFFF;letter-spacing:-.04em;line-height:1.1;margin-top:.25rem;">{total_articles:,}</div>
<div style="font-size:.72rem;color:#94A3B8;margin-top:.1rem;">articles indexed</div>
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def sidebar_label(text: str):
    html = f"""
<div style="font-size:.64rem;font-weight:850;color:#94A3B8;text-transform:uppercase;letter-spacing:.12em;margin:1.1rem 0 .42rem;">{escape(text)}</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def sidebar_stack(items):
    rows = ""

    for item in items:
        rows += f"""
<div style="display:flex;align-items:center;gap:.5rem;padding:.34rem 0;color:#CBD5E1;font-size:.75rem;">
<span style="width:6px;height:6px;border-radius:999px;background:#60A5FA;display:inline-block;"></span>
<span>{escape(str(item))}</span>
</div>
"""

    html = f"""
<div style="margin-top:1.4rem;padding-top:1.1rem;border-top:1px solid rgba(148,163,184,.18);">
<div style="font-size:.64rem;color:#94A3B8;font-weight:850;text-transform:uppercase;letter-spacing:.12em;">Pipeline Stack</div>
<div style="margin-top:.45rem;">{rows}</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "MarketMind AI",
    status: str = "Live",
):
    html = f"""
<div style="position:relative;overflow:hidden;margin-bottom:1.15rem;padding:1.35rem 1.45rem;border-radius:26px;border:1px solid rgba(226,232,240,.92);background:radial-gradient(circle at 7% 0%, rgba(37,99,235,.22), transparent 25rem),radial-gradient(circle at 80% 10%, rgba(139,92,246,.16), transparent 23rem),rgba(255,255,255,.86);box-shadow:0 20px 55px rgba(15,23,42,.10);backdrop-filter:blur(18px);">
<div style="position:absolute;right:-4rem;top:-5rem;width:16rem;height:16rem;border-radius:999px;background:rgba(37,99,235,.08);"></div>
<div style="position:relative;display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;">
<div>
<div style="display:inline-flex;align-items:center;gap:.45rem;margin-bottom:.55rem;">
<span style="width:8px;height:8px;border-radius:999px;background:#10B981;box-shadow:0 0 0 5px rgba(16,185,129,.12);"></span>
<span style="font-size:.72rem;font-weight:850;color:#2563EB;text-transform:uppercase;letter-spacing:.12em;">{escape(eyebrow)}</span>
</div>
<h1 style="font-size:2.05rem;font-weight:850;color:#0F172A;letter-spacing:-.055em;margin:0;line-height:1.05;">{escape(title)}</h1>
<p style="font-size:.92rem;color:#64748B;margin:.55rem 0 0;max-width:760px;line-height:1.55;">{escape(subtitle)}</p>
</div>
<div style="display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;justify-content:flex-end;">
<span style="background:#ECFDF5;color:#047857;font-size:.72rem;font-weight:850;padding:.42rem .75rem;border-radius:999px;border:1px solid #A7F3D0;white-space:nowrap;">● {escape(status)}</span>
</div>
</div>
</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def metric_card(
    col,
    title: str,
    value: str,
    delta: Optional[str] = None,
    delta_good: bool = True,
    accent: str = "#2563EB",
    caption: Optional[str] = None,
    icon: str = "",
):
    delta_html = ""

    if delta not in (None, ""):
        color = "#059669" if delta_good else "#DC2626"
        bg = "#ECFDF5" if delta_good else "#FEF2F2"
        arrow = "↑" if delta_good else "↓"

        delta_html = f"""
<div style="display:flex;align-items:center;gap:.45rem;margin-top:.75rem;">
<span style="font-size:.74rem;font-weight:850;color:{color};background:{bg};padding:.24rem .5rem;border-radius:999px;">{arrow} {escape(str(delta))}</span>
<span style="font-size:.72rem;color:#94A3B8;">vs previous day</span>
</div>
"""

    caption_html = ""

    if caption:
        caption_html = f"""
<div style="font-size:.72rem;color:#94A3B8;margin-top:.45rem;">{escape(caption)}</div>
"""

    icon_html = ""

    if icon:
        icon_html = f"""
<div style="width:2.25rem;height:2.25rem;border-radius:14px;background:{accent}14;color:{accent};display:flex;align-items:center;justify-content:center;font-size:1rem;font-weight:800;">{escape(icon)}</div>
"""

    html = f"""
<div style="background:rgba(255,255,255,.92);border-radius:22px;border:1px solid rgba(226,232,240,.95);padding:1.1rem 1.15rem 1rem;position:relative;overflow:hidden;min-height:132px;box-shadow:0 12px 32px rgba(15,23,42,.07);backdrop-filter:blur(14px);">
<div style="position:absolute;inset:0 0 auto 0;height:4px;background:linear-gradient(90deg,{accent},rgba(255,255,255,0));"></div>
<div style="position:absolute;right:-1.8rem;top:-2.2rem;width:6.5rem;height:6.5rem;border-radius:999px;background:{accent}12;"></div>
<div style="position:relative;display:flex;align-items:flex-start;justify-content:space-between;gap:.75rem;">
<div style="min-width:0;">
<div style="font-size:.68rem;font-weight:850;color:#94A3B8;text-transform:uppercase;letter-spacing:.10em;">{escape(title)}</div>
<div style="font-size:1.9rem;font-weight:850;color:#0F172A;margin-top:.48rem;line-height:1;letter-spacing:-.055em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{escape(value)}</div>
{delta_html}
{caption_html}
</div>
{icon_html}
</div>
</div>
"""

    col.markdown(html, unsafe_allow_html=True)


def insight_card(
    col,
    title: str,
    value: str,
    body: str,
    accent: str = "#2563EB",
    icon: str = "✨",
):
    html = f"""
<div style="background:rgba(255,255,255,.92);border-radius:22px;border:1px solid rgba(226,232,240,.95);padding:1.15rem;min-height:145px;box-shadow:0 12px 32px rgba(15,23,42,.07);position:relative;overflow:hidden;">
<div style="position:absolute;right:-2rem;top:-2rem;width:7rem;height:7rem;border-radius:999px;background:{accent}12;"></div>
<div style="position:relative;">
<div style="width:2.3rem;height:2.3rem;border-radius:14px;background:{accent}14;color:{accent};display:flex;align-items:center;justify-content:center;font-size:1rem;font-weight:800;margin-bottom:.85rem;">{escape(icon)}</div>
<div style="font-size:.68rem;font-weight:850;color:#94A3B8;text-transform:uppercase;letter-spacing:.10em;">{escape(title)}</div>
<div style="font-size:1.65rem;font-weight:850;color:#0F172A;letter-spacing:-.045em;margin-top:.35rem;">{escape(value)}</div>
<div style="font-size:.82rem;color:#64748B;line-height:1.45;margin-top:.45rem;">{escape(body)}</div>
</div>
</div>
"""
    col.markdown(html, unsafe_allow_html=True)


def chart_header(title: str, subtitle: str = "", right: str = ""):
    subtitle_html = ""

    if subtitle:
        subtitle_html = f"""
<div style="font-size:.78rem;color:#94A3B8;margin-top:.18rem;line-height:1.45;">{escape(subtitle)}</div>
"""

    right_html = ""

    if right:
        right_html = f"""
<div style="font-size:.72rem;color:#64748B;background:#F8FAFC;border:1px solid #E2E8F0;padding:.28rem .55rem;border-radius:999px;">{escape(right)}</div>
"""

    html = f"""
<div style="padding:1.1rem 1.2rem 0;display:flex;align-items:flex-start;justify-content:space-between;gap:1rem;">
<div>
<div style="font-size:.98rem;font-weight:850;color:#0F172A;letter-spacing:-.02em;">{escape(title)}</div>
{subtitle_html}
</div>
{right_html}
</div>
"""

    st.markdown(html, unsafe_allow_html=True)


def section_label(text: str):
    html = f"""
<div style="font-size:.68rem;font-weight:850;color:#94A3B8;text-transform:uppercase;letter-spacing:.12em;margin:1.35rem 0 .7rem;">{escape(text)}</div>
"""
    st.markdown(html, unsafe_allow_html=True)


def badge(text: str, color: str = "#2563EB") -> str:
    return (
        f'<span style="background:{color}14;color:{color};font-size:.70rem;'
        f'font-weight:800;padding:.22rem .58rem;border-radius:999px;'
        f'border:1px solid {color}24;">{escape(text)}</span>'
    )


def empty_state(
    title: str,
    body: str,
    command: Optional[str] = None,
    icon: str = "🚀",
):
    command_html = ""

    if command:
        command_html = f"""
<div style="margin-top:1rem;text-align:left;background:#0F172A;color:#E2E8F0;border-radius:14px;padding:.85rem 1rem;font-family:ui-monospace, SFMono-Regular, Menlo, monospace;font-size:.82rem;">{escape(command)}</div>
"""

    html = f"""
<div style="text-align:center;padding:3rem 1.3rem;">
<div style="font-size:3rem;margin-bottom:.85rem;">{escape(icon)}</div>
<div style="font-size:1.35rem;font-weight:850;color:#0F172A;letter-spacing:-.03em;margin-bottom:.45rem;">{escape(title)}</div>
<div style="font-size:.92rem;color:#64748B;line-height:1.55;max-width:520px;margin:0 auto;">{escape(body)}</div>
{command_html}
</div>
"""

    st.markdown(html, unsafe_allow_html=True)


def article_card(
    title: str,
    url: str,
    section: str,
    published_at: str,
    sentiment: str,
):
    sentiment_clean = str(sentiment or "neutral").lower()

    palette = {
        "positive": ("Positive", "#059669", "#ECFDF5"),
        "negative": ("Negative", "#DC2626", "#FEF2F2"),
        "neutral": ("Neutral", "#64748B", "#F8FAFC"),
    }

    label, color, bg = palette.get(
        sentiment_clean,
        (sentiment_clean.capitalize(), "#64748B", "#F8FAFC"),
    )

    short_title = str(title or "Untitled")

    if len(short_title) > 92:
        short_title = short_title[:89].rstrip() + "…"

    html = f"""
<div style="padding:.88rem 1.15rem;border-top:1px solid #F1F5F9;transition:background 160ms ease;">
<a href="{escape(str(url or '#'), quote=True)}" target="_blank" style="display:block;font-size:.88rem;font-weight:750;color:#0F172A;text-decoration:none;line-height:1.42;letter-spacing:-.01em;">{escape(short_title)}</a>
<div style="margin-top:.48rem;display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;">
<span style="font-size:.68rem;font-weight:850;color:{color};background:{bg};padding:.20rem .55rem;border-radius:999px;border:1px solid {color}22;">{escape(label)}</span>
<span style="font-size:.72rem;color:#94A3B8;">{escape(str(section).capitalize())} · {escape(str(published_at)[:10])}</span>
</div>
</div>
"""

    st.markdown(html, unsafe_allow_html=True)