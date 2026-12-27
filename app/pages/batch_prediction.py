import streamlit as st
import pandas as pd

from app.components.data_loader import (
    validate_batch_csv,
    load_model_pipeline,
    predict_customers,
)


st.title("📂 Batch Customer Churn Prediction")

st.write(
    "Upload a CSV file to predict churn probability "
    "for multiple customers."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload Customer CSV",
    type=["csv"],
    key="batch_customer_upload",
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(data.head(10), width="stretch")

        st.info(f"Uploaded customers: {len(data):,}")

        if st.button(
            "Predict All Customers",
            type="primary",
            key="predict_all_customers",
        ):

            if data.empty:
                st.error("The uploaded CSV file is empty.")

            else:
                with st.spinner("Validating customer data..."):

                    input_data, customer_ids, warnings = (
                        validate_batch_csv(data)
                    )

                for warning in warnings:
                    st.warning(warning)

                if input_data.empty:
                    st.error(
                        "No valid customer records are available "
                        "for prediction."
                    )

                else:
                    with st.spinner("Generating predictions..."):

                        # Load trained model
                        model = load_model_pipeline()

                        # Generate predictions
                        predictions = predict_customers(
                            model,
                            input_data,
                        )

                        # Prepare final results
                        results = data.copy().reset_index(drop=True)

                        if customer_ids is not None:
                            results["Customer_ID"] = (
                                customer_ids.reset_index(drop=True)
                            )

                        results["Churn_Prediction"] = (
                            predictions["Predicted_Churn"].values
                        )

                        results["Churn_Probability"] = (
                            predictions["Churn_Probability"].values
                        )

                        results["Churn_Probability_Pct"] = (
                            predictions["Churn_Probability_Pct"].values
                        )

                        results["Risk_Level"] = (
                            predictions["Risk_Level"].values
                        )

                    # Save latest batch results for Reports page
                    st.session_state["last_batch_results"] = (
                        results.copy()
                    )

                    st.success("Batch prediction completed!")

                    st.divider()

                    # Prediction results
                    st.subheader("📊 Prediction Results")

                    st.dataframe(
                        results,
                        width="stretch",
                    )

                    # Summary metrics
                    total_customers = len(results)

                    churn_customers = int(
                        (results["Churn_Prediction"] == "Yes").sum()
                    )

                    retained_customers = (
                        total_customers - churn_customers
                    )

                    low_risk = int(
                        (results["Risk_Level"] == "Low").sum()
                    )

                    medium_risk = int(
                        (results["Risk_Level"] == "Medium").sum()
                    )

                    high_risk = int(
                        (results["Risk_Level"] == "High").sum()
                    )

                    churn_rate = (
                        churn_customers / total_customers * 100
                        if total_customers else 0
                    )

                    st.subheader("Customer Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Customers",
                        f"{total_customers:,}",
                    )

                    col2.metric(
                        "Predicted Churn",
                        f"{churn_customers:,}",
                    )

                    col3.metric(
                        "Churn Rate",
                        f"{churn_rate:.2f}%",
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Retained Customers",
                        f"{retained_customers:,}",
                    )

                    col2.metric(
                        "Low Risk",
                        f"{low_risk:,}",
                    )

                    col3.metric(
                        "Medium Risk",
                        f"{medium_risk:,}",
                    )

                    st.metric(
                        "High Risk Customers",
                        f"{high_risk:,}",
                    )

                    # Download results
                    st.divider()

                    st.subheader("Download Prediction Report")

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction Results",
                        data=csv_data,
                        file_name="customer_churn_predictions.csv",
                        mime="text/csv",
                        width="stretch",
                    )

    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file contains no data.")

    except pd.errors.ParserError:
        st.error("Unable to read the CSV file. Check its format.")

    except Exception as error:
        st.error(f"Batch prediction failed: {error}")
        st.exception(error)


# Show previous batch results if available
if "last_batch_results" in st.session_state:

    st.divider()

    with st.expander("View Previous Batch Prediction"):

        previous_results = st.session_state[
            "last_batch_results"
        ]

        st.dataframe(
            previous_results,
            width="stretch",
        )

        st.caption(
            f"Previous batch records: {len(previous_results):,}"
        )