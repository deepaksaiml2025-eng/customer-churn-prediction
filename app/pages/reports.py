import streamlit as st
import pandas as pd
import plotly.express as px

from app.components.data_loader import (
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    MODEL_PATH,
    load_model_metadata,
    load_model_comparison_df,
    score_reference_dataset,
)


def render_reports():
    st.title("📑 Reports & Model Evaluation")
    st.caption(
        "Model performance, customer risk summaries, "
        "evaluation metrics and downloadable reports."
    )

    try:
        # Load scored customer data
        scored_df = score_reference_dataset()

        if scored_df is None or scored_df.empty:
            st.warning("No scored customer data is available.")
            return

        scored_df = scored_df.copy()

        if "Risk_Level" not in scored_df.columns:
            st.error("Risk_Level column is missing from scored data.")
            return

        # Risk summary
        high_risk_df = scored_df[
            scored_df["Risk_Level"] == "High"
        ]

        medium_risk_df = scored_df[
            scored_df["Risk_Level"] == "Medium"
        ]

        low_risk_df = scored_df[
            scored_df["Risk_Level"] == "Low"
        ]

        total_customers = len(scored_df)
        high_risk_count = len(high_risk_df)
        medium_risk_count = len(medium_risk_df)
        low_risk_count = len(low_risk_df)

        high_risk_pct = (
            high_risk_count / total_customers * 100
            if total_customers else 0
        )

        medium_risk_pct = (
            medium_risk_count / total_customers * 100
            if total_customers else 0
        )

        low_risk_pct = (
            low_risk_count / total_customers * 100
            if total_customers else 0
        )

        st.subheader("Customer Risk Summary")

        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Total Customers", f"{total_customers:,}")
        k2.metric(
            "High-Risk Customers",
            f"{high_risk_count:,}",
            f"{high_risk_pct:.1f}%",
        )
        k3.metric(
            "Medium-Risk Customers",
            f"{medium_risk_count:,}",
            f"{medium_risk_pct:.1f}%",
        )
        k4.metric(
            "Low-Risk Customers",
            f"{low_risk_count:,}",
            f"{low_risk_pct:.1f}%",
        )

        st.caption(
            f"Low Risk: Probability < {LOW_RISK_THRESHOLD:.2f} | "
            f"High Risk: Probability ≥ {HIGH_RISK_THRESHOLD:.2f}"
        )

        st.divider()

        # Risk distribution chart
        st.subheader("Risk Distribution Report")

        risk_summary = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Customers": [
                high_risk_count,
                medium_risk_count,
                low_risk_count,
            ],
        })

        c1, c2 = st.columns(2)

        with c1:
            fig_risk = px.pie(
                risk_summary,
                names="Risk Level",
                values="Customers",
                hole=0.55,
                title="Customer Risk Distribution",
            )
            st.plotly_chart(fig_risk, width="stretch")

        with c2:
            fig_risk_bar = px.bar(
                risk_summary,
                x="Risk Level",
                y="Customers",
                text="Customers",
                title="Risk Category Comparison",
            )
            st.plotly_chart(fig_risk_bar, width="stretch")

        st.divider()

        # Model comparison
        st.subheader("Model Performance Comparison")

        comparison_df = load_model_comparison_df()

        if comparison_df is None or comparison_df.empty:
            st.warning("Model comparison report is unavailable.")
        else:
            st.dataframe(
                comparison_df,
                width="stretch",
                hide_index=True,
            )

            # Identify metric columns for chart
            metric_candidates = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "F1-Score",
                "ROC-AUC",
                "ROC_AUC",
            ]

            metric_columns = [
                col for col in comparison_df.columns
                if col in metric_candidates
            ]

            model_column = next(
                (
                    col for col in comparison_df.columns
                    if col.lower() in [
                        "model",
                        "model_name",
                        "classifier",
                        "algorithm",
                    ]
                ),
                None,
            )

            if model_column and metric_columns:
                chart_df = comparison_df[
                    [model_column] + metric_columns
                ].copy()

                chart_long = chart_df.melt(
                    id_vars=model_column,
                    var_name="Metric",
                    value_name="Score",
                )

                chart_long["Score"] = pd.to_numeric(
                    chart_long["Score"],
                    errors="coerce",
                )

                chart_long = chart_long.dropna(subset=["Score"])

                if not chart_long.empty:
                    fig_models = px.bar(
                        chart_long,
                        x="Metric",
                        y="Score",
                        color=model_column,
                        barmode="group",
                        title="Model Evaluation Metrics",
                    )

                    fig_models.update_layout(
                        yaxis_title="Evaluation Score",
                        xaxis_title="Metric",
                        yaxis_range=[0, 1],
                    )

                    st.plotly_chart(
                        fig_models,
                        width="stretch",
                    )

        st.divider()

        # Model metadata
        st.subheader("Model Information")

        metadata = load_model_metadata()

        if isinstance(metadata, dict) and metadata:
            st.json(metadata)
        else:
            st.info("Model metadata is unavailable.")

        if MODEL_PATH.exists():
            file_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
            st.success(
                f"Model file found: {MODEL_PATH.name} "
                f"({file_size_mb:.2f} MB)"
            )
        else:
            st.error("Trained model file was not found.")

        st.divider()

        # Download reports
        st.subheader("Download Reports")

        c1, c2 = st.columns(2)

        with c1:
            scored_csv = scored_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Complete Prediction Report",
                data=scored_csv,
                file_name="customer_churn_prediction_report.csv",
                mime="text/csv",
                width="stretch",
            )

        with c2:
            risk_csv = risk_summary.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Risk Summary",
                data=risk_csv,
                file_name="customer_risk_summary.csv",
                mime="text/csv",
                width="stretch",
            )

        # Latest batch results, if available
        st.divider()
        st.subheader("Latest Batch Prediction Report")

        last_batch_results = st.session_state.get(
            "last_batch_results"
        )

        if isinstance(last_batch_results, pd.DataFrame):
            if not last_batch_results.empty:
                st.success(
                    f"Latest batch contains "
                    f"{len(last_batch_results):,} customer records."
                )

                st.dataframe(
                    last_batch_results.head(20),
                    width="stretch",
                )

                batch_csv = last_batch_results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Latest Batch Results",
                    data=batch_csv,
                    file_name="latest_batch_prediction_results.csv",
                    mime="text/csv",
                )
            else:
                st.info("The latest batch prediction is empty.")
        else:
            st.info(
                "No batch prediction has been saved in this session yet."
            )

    except Exception as error:
        st.error(f"Reports page error: {error}")
        st.exception(error)


render_reports()