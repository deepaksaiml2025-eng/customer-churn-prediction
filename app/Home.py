"""Streamlit entry point & Page 1: Executive Churn Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.data_loader import (  # noqa: E402
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    load_model_metadata,
    score_reference_dataset,
)
from app.components.theme import (  # noqa: E402
    ACCENT_BLUE,
    ACCENT_INDIGO,
    COLOR_HIGH,
    COLOR_LOW,
    COLOR_MEDIUM,
    apply_theme,
    render_kpi_card,
    render_page_header,
    style_plotly_figure,
)

st.set_page_config(
    page_title="ChurnIQ — Customer Churn & Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()


def render_dashboard() -> None:
    """Render Page 1: Executive Dashboard."""
    render_page_header(
        "Executive Churn Dashboard",
        "Real-time portfolio overview combining historical churn outcomes with Random Forest risk scoring.",
    )

    try:
        scored_df = score_reference_dataset()
        metadata = load_model_metadata()
    except Exception:
        st.error(
            "Unable to load the analytics dataset or trained model pipeline. "
            "Please verify that dataset/cleaned_customer_churn.csv and models/churn_model.pkl exist."
        )
        return

    total_customers = len(scored_df)
    churned_count = int((scored_df["Churn"] == 1).sum())
    retained_count = int((scored_df["Churn"] == 0).sum())
    churn_pct = churned_count / total_customers * 100
    high_risk_count = int((scored_df["Risk_Level"] == "High").sum())
    high_risk_pct = high_risk_count / total_customers * 100

    # Top KPI Row (5 cards)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Customers", f"{total_customers:,}", "Active & churned records", ACCENT_BLUE)
    with k2:
        render_kpi_card("Churned Customers", f"{churned_count:,}", "Actual label: Churn = Yes", COLOR_HIGH)
    with k3:
        render_kpi_card("Retained Customers", f"{retained_count:,}", "Actual label: Churn = No", COLOR_LOW)
    with k4:
        render_kpi_card("Overall Churn Rate", f"{churn_pct:.2f}%", "Baseline portfolio rate", COLOR_MEDIUM)
    with k5:
        render_kpi_card(
            "High-Risk Customers",
            f"{high_risk_count:,}",
            f"{high_risk_pct:.1f}% with prob ≥ {int(HIGH_RISK_THRESHOLD * 100)}%",
            ACCENT_INDIGO,
        )

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    # Row 1: Churn Distribution + Contract Distribution
    c1, c2 = st.columns(2)
    with c1:
        dist_df = pd.DataFrame(
            {
                "Status": ["Retained (No)", "Churned (Yes)"],
                "Customers": [retained_count, churned_count],
            }
        )
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=dist_df["Status"],
                    values=dist_df["Customers"],
                    hole=0.62,
                    marker={"colors": [COLOR_LOW, COLOR_HIGH], "line": {"color": "#0B1220", "width": 2}},
                    textinfo="percent+label",
                    textfont={"size": 12, "color": "#F1F5F9"},
                    hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        fig_donut.add_annotation(
            text=f"<b>{churn_pct:.1f}%</b><br><span style='font-size:11px;color:#94A3B8'>Churn Rate</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 18, "color": "#F1F5F9"},
        )
        style_plotly_figure(fig_donut, "Churn Distribution", height=360)
        fig_donut.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.05, "x": 0.25})
        st.plotly_chart(fig_donut, width="stretch")

    with c2:
        contract_df = (
            scored_df.assign(Status=scored_df["Churn"].map({0: "Retained", 1: "Churned"}))
            .groupby(["Contract", "Status"], as_index=False)
            .size()
            .rename(columns={"size": "Customers"})
        )
        fig_contract = px.bar(
            contract_df,
            x="Contract",
            y="Customers",
            color="Status",
            barmode="group",
            category_orders={"Contract": ["Month-to-month", "One year", "Two year"]},
            color_discrete_map={"Retained": COLOR_LOW, "Churned": COLOR_HIGH},
            text_auto=True,
        )
        fig_contract.update_traces(textposition="outside", textfont={"size": 11, "color": "#CBD5E1"})
        style_plotly_figure(fig_contract, "Customer Distribution by Contract Type", height=360)
        fig_contract.update_layout(xaxis_title="", yaxis_title="Customers")
        st.plotly_chart(fig_contract, width="stretch")

    # Row 2: Monthly Charges Analysis + Model Risk Tier Breakdown
    c3, c4 = st.columns([1.45, 1])
    with c3:
        charges_df = scored_df[["MonthlyCharges", "Churn"]].copy()
        charges_df["Status"] = charges_df["Churn"].map({0: "Retained", 1: "Churned"})
        fig_charges = px.histogram(
            charges_df,
            x="MonthlyCharges",
            color="Status",
            nbins=30,
            barmode="overlay",
            opacity=0.68,
            color_discrete_map={"Retained": COLOR_LOW, "Churned": COLOR_HIGH},
        )
        style_plotly_figure(fig_charges, "Monthly Charges Distribution: Churned vs. Retained", height=360)
        fig_charges.update_layout(
            xaxis_title="Monthly Charges ($)",
            yaxis_title="Number of Customers",
        )
        st.plotly_chart(fig_charges, width="stretch")

    with c4:
        tier_order = ["Low", "Medium", "High"]
        tier_counts = (
            scored_df["Risk_Level"]
            .value_counts()
            .reindex(tier_order, fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Customers"]
        tier_counts["Share (%)"] = (tier_counts["Customers"] / total_customers * 100).round(1)

        fig_risk = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Customers",
            color="Risk Tier",
            color_discrete_map={"Low": COLOR_LOW, "Medium": COLOR_MEDIUM, "High": COLOR_HIGH},
            text=tier_counts.apply(lambda r: f"{int(r['Customers']):,}<br>({r['Share (%)']:.1f}%)", axis=1),
        )
        fig_risk.update_traces(textposition="outside", textfont={"size": 11, "color": "#F1F5F9"})
        style_plotly_figure(fig_risk, "Predicted Risk Tier Breakdown", height=360)
        fig_risk.update_layout(
            showlegend=False,
            xaxis_title=f"Low < {int(LOW_RISK_THRESHOLD*100)}% | Med {int(LOW_RISK_THRESHOLD*100)}–{int(HIGH_RISK_THRESHOLD*100)-1}% | High ≥ {int(HIGH_RISK_THRESHOLD*100)}%",
            yaxis_title="Customers",
            yaxis_range=[0, max(tier_counts["Customers"]) * 1.24],
        )
        st.plotly_chart(fig_risk, width="stretch")

    # Compact Model Snapshot Banner
    model_name = metadata.get("selected_model", "Random Forest")
    rf_row = next(
        (r for r in metadata.get("comparison_table", []) if r.get("model") == model_name),
        {},
    )
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="panel-title">Active Production Model Snapshot</div>
            <span style="color:#CBD5E1;font-size:0.9rem;">
                <b>Model:</b> {model_name} &nbsp;|&nbsp;
                <b>Test Recall (Churn=1):</b> {rf_row.get('recall', 'N/A')} &nbsp;|&nbsp;
                <b>Test F1-Score:</b> {rf_row.get('f1_score', 'N/A')} &nbsp;|&nbsp;
                <b>Test ROC-AUC:</b> {rf_row.get('roc_auc', 'N/A')} &nbsp;|&nbsp;
                <b>Artifact:</b> <code>models/churn_model.pkl</code>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Configure sidebar branding and multi-page navigation."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">📊 ChurnIQ Analytics</p>
                <p class="sidebar-brand-sub">Customer Churn &amp; Retention Suite</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pages = [
        st.Page(render_dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
        st.Page("pages/prediction.py", title="Customer Churn Prediction", icon=":material/person_search:"),
        st.Page("pages/batch_prediction.py", title="Batch Prediction", icon=":material/upload_file:"),
        st.Page("pages/analytics.py", title="Churn Analytics", icon=":material/analytics:"),
        st.Page("pages/risk_analysis.py", title="Risk Analysis", icon=":material/warning:"),
        st.Page("pages/reports.py", title="Reports", icon=":material/description:"),
    ]
    nav = st.navigation(pages)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-footer">
                <b>Model Pipeline:</b> Random Forest<br/>
                <b>Preprocessing:</b> Scikit-learn ColumnTransformer<br/>
                <b>Dataset:</b> IBM Telco Churn (7,043 rows)
            </div>
            """,
            unsafe_allow_html=True,
        )

    nav.run()


if __name__ == "__main__":
    main()
