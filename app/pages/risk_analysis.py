import streamlit as st
import pandas as pd
import plotly.express as px

from app.components.data_loader import (
    load_model_pipeline,
    score_reference_dataset,
    get_feature_importance_tables,
)


def render_risk_analysis():
    st.title("⚠️ Customer Risk Analysis")
    st.caption("Identify high-risk customers and understand important churn factors.")

    try:
        # Load model and scored customer data
        model = load_model_pipeline()
        scored_df = score_reference_dataset()

        if scored_df is None or scored_df.empty:
            st.warning("No scored customer records are available.")
            return

        scored_df = scored_df.copy()

        required_columns = ["Risk_Level", "Churn_Probability"]
        missing_columns = [
            col for col in required_columns
            if col not in scored_df.columns
        ]

        if missing_columns:
            st.error(f"Missing prediction columns: {missing_columns}")
            return

        # Risk counts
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

        high_count = len(high_risk_df)
        medium_count = len(medium_risk_df)
        low_count = len(low_risk_df)

        high_pct = high_count / total_customers * 100
        medium_pct = medium_count / total_customers * 100
        low_pct = low_count / total_customers * 100

        # KPI cards
        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Total Customers", f"{total_customers:,}")
        k2.metric("High Risk", f"{high_count:,}", f"{high_pct:.1f}%")
        k3.metric("Medium Risk", f"{medium_count:,}", f"{medium_pct:.1f}%")
        k4.metric("Low Risk", f"{low_count:,}", f"{low_pct:.1f}%")

        st.divider()

        # Risk distribution
        st.subheader("Customer Risk Distribution")

        risk_df = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Customers": [high_count, medium_count, low_count],
        })

        c1, c2 = st.columns(2)

        with c1:
            fig_risk = px.pie(
                risk_df,
                names="Risk Level",
                values="Customers",
                hole=0.55,
                title="Risk Level Distribution",
            )
            st.plotly_chart(fig_risk, width="stretch")

        with c2:
            fig_risk_bar = px.bar(
                risk_df,
                x="Risk Level",
                y="Customers",
                text="Customers",
                title="Customers by Risk Level",
            )
            st.plotly_chart(fig_risk_bar, width="stretch")

        st.divider()

        # Churn probability distribution
        st.subheader("Churn Probability Distribution")

        scored_df["Churn_Probability_Pct"] = (
            pd.to_numeric(
                scored_df["Churn_Probability"],
                errors="coerce",
            ) * 100
        )

        fig_probability = px.histogram(
            scored_df.dropna(subset=["Churn_Probability_Pct"]),
            x="Churn_Probability_Pct",
            nbins=20,
            title="Customer Churn Probability",
            labels={
                "Churn_Probability_Pct": "Churn Probability (%)"
            },
        )

        st.plotly_chart(fig_probability, width="stretch")

        st.divider()

        # Feature importance
        st.subheader("Important Churn Factors")

        importance_result = get_feature_importance_tables(model)

        grouped_df = None

        if isinstance(importance_result, pd.DataFrame):
            grouped_df = importance_result.copy()

        elif isinstance(importance_result, (tuple, list)):
            for item in importance_result:
                if isinstance(item, pd.DataFrame) and not item.empty:
                    grouped_df = item.copy()
                    break

        if grouped_df is None or grouped_df.empty:
            st.info("Feature importance data is unavailable.")
        else:
            # Find likely feature and importance columns
            feature_col = next(
                (
                    col for col in grouped_df.columns
                    if col.lower() in [
                        "feature",
                        "original_feature",
                        "feature_name",
                        "variable",
                    ]
                ),
                None,
            )

            importance_col = next(
                (
                    col for col in grouped_df.columns
                    if col.lower() in [
                        "importance",
                        "feature_importance",
                        "mean_importance",
                        "importance_score",
                    ]
                ),
                None,
            )

            if feature_col is None or importance_col is None:
                st.info(
                    "Feature importance table does not contain "
                    "recognised feature and importance columns."
                )
                st.dataframe(grouped_df, width="stretch")
            else:
                grouped_df[importance_col] = pd.to_numeric(
                    grouped_df[importance_col],
                    errors="coerce",
                )

                grouped_df = grouped_df.dropna(
                    subset=[importance_col]
                ).sort_values(
                    importance_col,
                    ascending=False,
                )

                if not grouped_df.empty:
                    top_features = grouped_df.head(10)

                    fig_importance = px.bar(
                        top_features.sort_values(
                            importance_col,
                            ascending=True,
                        ),
                        x=importance_col,
                        y=feature_col,
                        orientation="h",
                        title="Top 10 Important Churn Features",
                        labels={
                            importance_col: "Importance",
                            feature_col: "Feature",
                        },
                    )

                    st.plotly_chart(
                        fig_importance,
                        width="stretch",
                    )

                    st.dataframe(
                        top_features,
                        width="stretch",
                    )

        st.divider()

        # High-risk customer records
        st.subheader("High-Risk Customer Records")

        if high_risk_df.empty:
            st.success("No high-risk customers were identified.")
        else:
            display_columns = [
                col for col in [
                    "customerID",
                    "CustomerID",
                    "tenure",
                    "Contract",
                    "MonthlyCharges",
                    "Churn_Probability",
                    "Churn_Probability_Pct",
                    "Risk_Level",
                ]
                if col in high_risk_df.columns
            ]

            st.dataframe(
                high_risk_df[display_columns]
                .sort_values(
                    "Churn_Probability",
                    ascending=False,
                ),
                width="stretch",
            )

            high_csv = high_risk_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "⬇️ Download High-Risk Customers",
                data=high_csv,
                file_name="high_risk_customers.csv",
                mime="text/csv",
            )

        with st.expander("View Medium-Risk Customers"):
            st.dataframe(medium_risk_df, width="stretch")

        with st.expander("View Low-Risk Customers"):
            st.dataframe(low_risk_df, width="stretch")

    except Exception as error:
        st.error(f"Risk analysis page error: {error}")
        st.exception(error)


render_risk_analysis()