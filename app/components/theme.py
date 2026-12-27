"""Shared Dark Navy SaaS styling, Plotly theme, and UI components."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

# Consistent Dark Navy SaaS Palette
NAVY_BG = "#0B1220"
SIDEBAR_BG = "#0F172A"
CARD_BG = "#111C31"
BORDER = "#1E293B"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#38BDF8"
ACCENT_INDIGO = "#6366F1"
COLOR_LOW = "#10B981"      # Retained / Low risk
COLOR_MEDIUM = "#F59E0B"   # Medium risk
COLOR_HIGH = "#F43F5E"     # Churned / High risk


def apply_theme() -> None:
    """Inject clean, restrained Dark Navy SaaS CSS across all pages."""
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }}

            .stApp {{
                background-color: {NAVY_BG};
                color: {TEXT_PRIMARY};
            }}

            section[data-testid="stSidebar"] {{
                background-color: {SIDEBAR_BG};
                border-right: 1px solid {BORDER};
            }}

            .block-container {{
                padding-top: 1.6rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }}

            /* Brand block in sidebar */
            .sidebar-brand {{
                padding: 0.4rem 0.25rem 1rem 0.25rem;
                border-bottom: 1px solid {BORDER};
                margin-bottom: 0.9rem;
            }}
            .sidebar-brand-title {{
                font-size: 1.05rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                letter-spacing: -0.01em;
                margin: 0;
            }}
            .sidebar-brand-sub {{
                font-size: 0.78rem;
                color: {TEXT_MUTED};
                margin: 0.2rem 0 0 0;
            }}

            /* Page Header */
            .page-header {{
                margin-bottom: 1.4rem;
                padding-bottom: 0.85rem;
                border-bottom: 1px solid {BORDER};
            }}
            .page-title {{
                font-size: 1.75rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                margin: 0;
                letter-spacing: -0.02em;
            }}
            .page-subtitle {{
                font-size: 0.95rem;
                color: {TEXT_MUTED};
                margin: 0.35rem 0 0 0;
            }}

            /* KPI Cards */
            .kpi-card {{
                background: linear-gradient(180deg, #132038 0%, {CARD_BG} 100%);
                border: 1px solid {BORDER};
                border-radius: 12px;
                padding: 1.05rem 1.2rem;
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
                height: 100%;
            }}
            .kpi-label {{
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {TEXT_MUTED};
                margin-bottom: 0.45rem;
            }}
            .kpi-value {{
                font-size: 1.7rem;
                font-weight: 700;
                color: {TEXT_PRIMARY};
                line-height: 1.15;
                margin: 0;
            }}
            .kpi-delta {{
                font-size: 0.8rem;
                margin-top: 0.35rem;
                color: {TEXT_MUTED};
            }}

            /* Panel Card */
            .panel-card {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER};
                border-radius: 12px;
                padding: 1.2rem 1.35rem;
                margin-bottom: 1rem;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
            }}
            .panel-title {{
                font-size: 1rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.65rem 0;
            }}

            /* Risk Badge */
            .risk-badge {{
                display: inline-block;
                padding: 0.3rem 0.8rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.03em;
                text-transform: uppercase;
            }}
            .risk-low {{
                background-color: rgba(16, 185, 129, 0.16);
                color: {COLOR_LOW};
                border: 1px solid rgba(16, 185, 129, 0.45);
            }}
            .risk-medium {{
                background-color: rgba(245, 158, 11, 0.16);
                color: {COLOR_MEDIUM};
                border: 1px solid rgba(245, 158, 11, 0.45);
            }}
            .risk-high {{
                background-color: rgba(244, 63, 94, 0.16);
                color: {COLOR_HIGH};
                border: 1px solid rgba(244, 63, 94, 0.45);
            }}

            /* Form & Buttons polish */
            div[data-testid="stForm"] {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER};
                border-radius: 12px;
                padding: 1.25rem;
            }}
            .stButton > button, .stDownloadButton > button {{
                border-radius: 8px;
                font-weight: 600;
            }}

            /* Footer note */
            .sidebar-footer {{
                font-size: 0.74rem;
                color: {TEXT_MUTED};
                border-top: 1px solid {BORDER};
                margin-top: 1.25rem;
                padding-top: 0.75rem;
                line-height: 1.45;
            }}

            /* Subtle divider */
            hr {{
                border-color: {BORDER};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent top title and subtitle bar."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{html.escape(title)}</h1>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    note: str = "",
    accent: str = ACCENT_BLUE,
) -> None:
    """Render a styled SaaS KPI card with top accent border."""
    note_html = f'<div class="kpi-delta">{html.escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    """Return HTML pill badge for Low, Medium, or High risk."""
    cls_map = {
        "Low": "risk-low",
        "Medium": "risk-medium",
        "High": "risk-high",
    }
    cls = cls_map.get(risk_level, "risk-medium")
    return f'<span class="risk-badge {cls}">{html.escape(risk_level)} Risk</span>'


def style_plotly_figure(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
) -> go.Figure:
    """Apply consistent dark-navy styling to any Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 15, "color": TEXT_PRIMARY, "family": "Inter, sans-serif"},
            "x": 0.01,
            "xanchor": "left",
        }
        if title
        else None,
        paper_bgcolor=CARD_BG,
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#CBD5E1", "family": "Inter, sans-serif", "size": 12},
        height=height,
        margin={"l": 20, "r": 20, "t": 48 if title else 24, "b": 24},
        legend={
            "bgcolor": "rgba(15, 23, 42, 0.7)",
            "bordercolor": BORDER,
            "borderwidth": 1,
            "font": {"color": TEXT_PRIMARY},
        },
        xaxis={"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
        yaxis={"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
    )
    return fig
