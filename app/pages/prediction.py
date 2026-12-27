import streamlit as st

from app.components.data_loader import (
    FEATURE_OPTION_VALUES,
    validate_single_customer,
    load_model_pipeline,
    predict_customers,
)


st.title("📊 Customer Churn Prediction")
st.write("Enter customer details to predict the probability of customer churn.")

st.divider()

# Customer information
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", FEATURE_OPTION_VALUES["gender"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", FEATURE_OPTION_VALUES["Partner"])
    dependents = st.selectbox("Dependents", FEATURE_OPTION_VALUES["Dependents"])

    tenure = st.number_input(
        "Tenure (Months)", min_value=0, max_value=100, value=12
    )

    phone_service = st.selectbox(
        "Phone Service", FEATURE_OPTION_VALUES["PhoneService"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines", FEATURE_OPTION_VALUES["MultipleLines"]
    )

with col2:
    internet_service = st.selectbox(
        "Internet Service", FEATURE_OPTION_VALUES["InternetService"]
    )

    online_security = st.selectbox(
        "Online Security", FEATURE_OPTION_VALUES["OnlineSecurity"]
    )

    online_backup = st.selectbox(
        "Online Backup", FEATURE_OPTION_VALUES["OnlineBackup"]
    )

    device_protection = st.selectbox(
        "Device Protection", FEATURE_OPTION_VALUES["DeviceProtection"]
    )

    tech_support = st.selectbox(
        "Tech Support", FEATURE_OPTION_VALUES["TechSupport"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV", FEATURE_OPTION_VALUES["StreamingTV"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies", FEATURE_OPTION_VALUES["StreamingMovies"]
    )

col3, col4 = st.columns(2)

with col3:
    contract = st.selectbox(
        "Contract", FEATURE_OPTION_VALUES["Contract"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing", FEATURE_OPTION_VALUES["PaperlessBilling"]
    )

    payment_method = st.selectbox(
        "Payment Method", FEATURE_OPTION_VALUES["PaymentMethod"]
    )

with col4:
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )

    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )

st.divider()

if st.button("Predict Customer Churn", type="primary"):

    customer_record = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        # Validate customer information
        customer_df, warnings = validate_single_customer(customer_record)

        # Display validation warnings
        for warning in warnings:
            st.warning(warning)

        # Load trained model
        model = load_model_pipeline()

        # Generate prediction
        result = predict_customers(model, customer_df)

        prediction = result.iloc[0]["Predicted_Churn"]
        probability = result.iloc[0]["Churn_Probability"]
        risk_level = result.iloc[0]["Risk_Level"]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric("Predicted Churn", prediction)

        with col3:
            st.metric("Risk Level", risk_level)

        st.progress(float(probability))

        if risk_level == "High":
            st.error("High Risk – Customer may be likely to leave the service.")

        elif risk_level == "Medium":
            st.warning("Medium Risk – Customer needs attention and monitoring.")

        else:
            st.success("Low Risk – Customer is less likely to leave the service.")

    except Exception as error:
        st.error(f"Prediction failed: {error}")