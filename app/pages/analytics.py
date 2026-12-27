import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.components.data_loader import load_cleaned_dataset


def render_analytics():
    st.title("📊 Churn Analytics")
    st.caption("Explore customer churn patterns and business insights.")

    try:
        df = load_cleaned_dataset()

        if df is None or df.empty:
            st.warning("No customer dataset is available.")
            return

        if "Churn" not in df.columns:
            st.error("Churn column is missing from the dataset.")
            return

        df = df.copy()
        df["Churn"] = pd.to_numeric(df["Churn"], errors="coerce")
        df = df.dropna(subset=["Churn"])
        df["Churn"] = df["Churn"].astype(int)

        if df.empty:
            st.warning("No valid customer records are available.")
            return

        # Sidebar filters
        st.sidebar.header("Analytics Filters")

        filtered = df.copy()

        if "Contract" in df.columns:
            contract_options = sorted(df["Contract"].dropna().unique().tolist())
            selected_contracts = st.sidebar.multiselect(
                "Contract Type",
                contract_options,
                default=contract_options,
            )
            filtered = filtered[
                filtered["Contract"].isin(selected_contracts)
            ]

        if "InternetService" in df.columns:
            internet_options = sorted(
                df["InternetService"].dropna().unique().tolist()
            )
            selected_internet = st.sidebar.multiselect(
                "Internet Service",
                internet_options,
                default=internet_options,
            )
            filtered = filtered[
                filtered["InternetService"].isin(selected_internet)
            ]

        if "PaymentMethod" in df.columns:
            payment_options = sorted(
                df["PaymentMethod"].dropna().unique().tolist()
            )
            selected_payment = st.sidebar.multiselect(
                "Payment Method",
                payment_options,
                default=payment_options,
            )
            filtered = filtered[
                filtered["PaymentMethod"].isin(selected_payment)
            ]

        if filtered.empty:
            st.warning("No customers match the selected filters.")
            return

        # KPI metrics
        total_customers = len(filtered)
        churned_customers = int(filtered["Churn"].sum())
        retained_customers = total_customers - churned_customers
        churn_rate = (
            churned_customers / total_customers * 100
            if total_customers else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", f"{total_customers:,}")
        c2.metric("Churned Customers", f"{churned_customers:,}")
        c3.metric("Retained Customers", f"{retained_customers:,}")
        c4.metric("Churn Rate", f"{churn_rate:.2f}%")

        st.divider()

        # Churn distribution
        st.subheader("Customer Churn Distribution")

        c1, c2 = st.columns(2)

        with c1:
            churn_counts = (
                filtered["Churn"]
                .map({0: "Retained", 1: "Churned"})
                .value_counts()
                .reset_index()
            )
            churn_counts.columns = ["Customer Status", "Count"]

            fig_dist = px.pie(
                churn_counts,
                names="Customer Status",
                values="Count",
                hole=0.55,
                title="Churn Distribution",
            )
            st.plotly_chart(fig_dist, width="stretch")

        with c2:
            if "Contract" in filtered.columns:
                contract_df = (
                    filtered.groupby("Contract", observed=True)["Churn"]
                    .mean()
                    .mul(100)
                    .reset_index(name="Churn_Rate")
                )

                fig_contract = px.bar(
                    contract_df,
                    x="Contract",
                    y="Churn_Rate",
                    title="Churn Rate by Contract",
                    labels={"Churn_Rate": "Churn Rate (%)"},
                    text_auto=".1f",
                )
                st.plotly_chart(fig_contract, width="stretch")
            else:
                st.info("Contract information is unavailable.")

        st.divider()

        # Payment and internet service analysis
        st.subheader("Service and Payment Analysis")

        c1, c2 = st.columns(2)

        with c1:
            if "PaymentMethod" in filtered.columns:
                payment_df = (
                    filtered.groupby("PaymentMethod", observed=True)["Churn"]
                    .mean()
                    .mul(100)
                    .reset_index(name="Churn_Rate")
                )

                fig_payment = px.bar(
                    payment_df,
                    x="PaymentMethod",
                    y="Churn_Rate",
                    title="Churn Rate by Payment Method",
                    labels={"Churn_Rate": "Churn Rate (%)"},
                    text_auto=".1f",
                )
                fig_payment.update_layout(xaxis_tickangle=-25)
                st.plotly_chart(fig_payment, width="stretch")
            else:
                st.info("Payment method information is unavailable.")

        with c2:
            if "InternetService" in filtered.columns:
                internet_df = (
                    filtered.groupby("InternetService", observed=True)["Churn"]
                    .mean()
                    .mul(100)
                    .reset_index(name="Churn_Rate")
                )

                fig_internet = px.bar(
                    internet_df,
                    x="InternetService",
                    y="Churn_Rate",
                    title="Churn Rate by Internet Service",
                    labels={"Churn_Rate": "Churn Rate (%)"},
                    text_auto=".1f",
                )
                st.plotly_chart(fig_internet, width="stretch")
            else:
                st.info("Internet service information is unavailable.")

        st.divider()

        # Tenure analysis
        st.subheader("Customer Tenure Analysis")

        if "tenure" in filtered.columns:
            tenure_df = filtered.copy()
            tenure_df["Tenure Group"] = pd.cut(
                tenure_df["tenure"],
                bins=[-1, 12, 24, 36, 48, 60, 1000],
                labels=[
                    "0–12 Months",
                    "13–24 Months",
                    "25–36 Months",
                    "37–48 Months",
                    "49–60 Months",
                    "60+ Months",
                ],
            )

            tenure_summary = (
                tenure_df.groupby("Tenure Group", observed=False)["Churn"]
                .mean()
                .mul(100)
                .reset_index(name="Churn_Rate")
            )

            fig_tenure = px.line(
                tenure_summary,
                x="Tenure Group",
                y="Churn_Rate",
                markers=True,
                title="Churn Rate Across Customer Tenure",
                labels={"Churn_Rate": "Churn Rate (%)"},
            )
            st.plotly_chart(fig_tenure, width="stretch")
        else:
            st.info("Tenure information is unavailable.")

        # Monthly charges
        st.subheader("Monthly Charges Analysis")

        if "MonthlyCharges" in filtered.columns:
            fig_charges = px.box(
                filtered,
                x="Churn",
                y="MonthlyCharges",
                color="Churn",
                title="Monthly Charges: Retained vs Churned",
                labels={
                    "Churn": "Churn Status (0 = Retained, 1 = Churned)",
                    "MonthlyCharges": "Monthly Charges",
                },
            )
            st.plotly_chart(fig_charges, width="stretch")
        else:
            st.info("Monthly charges information is unavailable.")

        # Filtered data
        with st.expander("View Filtered Customer Data"):
            st.dataframe(filtered, width="stretch")

        csv_data = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Dataset",
            data=csv_data,
            file_name="filtered_churn_analytics.csv",
            mime="text/csv",
        )

    except Exception as error:
        st.error(f"Analytics page error: {error}")
        st.exception(error)


render_analytics()