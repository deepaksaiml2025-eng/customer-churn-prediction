import joblib
import streamlit as st
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Model file path
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"


@st.cache_resource
def load_model():
    """
    Load the trained Random Forest model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


def predict_customer(input_data):
    """
    Predict customer churn and probability.
    """

    model = load_model()

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    churn_probability = float(probabilities[1])

    return {
        "prediction": int(prediction),
        "churn_probability": churn_probability
    }
    