"""Cached artifact loaders, input validation, and safe prediction helpers.

Reuses the saved Joblib pipeline (models/churn_model.pkl) without retraining,
manual encoding, or manual scaling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import (  # noqa: E402
    BINARY_FLAG_COLUMNS,
    CATEGORICAL_COLUMNS,
    CLEANED_DATA_PATH,
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
    TARGET_COLUMN,
)

MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.pkl"
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_comparison.json"
MODEL_COMPARISON_CSV_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"

LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.65

INTERNET_ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FEATURE_OPTION_VALUES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["Fiber optic", "DSL", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@st.cache_resource(show_spinner=False)
def load_model_pipeline() -> Any:
    """Load and cache the trained scikit-learn Pipeline from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifact was not found. Please contact the administrator."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_cleaned_dataset() -> pd.DataFrame:
    """Load and cache the cleaned customer churn dataset (read-only)."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError("Cleaned analytics dataset is unavailable.")
    return pd.read_csv(CLEANED_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    """Load saved evaluation metadata JSON."""
    if not MODEL_METADATA_PATH.exists():
        return {}
    return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_comparison_df() -> pd.DataFrame:
    """Load saved model comparison CSV."""
    if not MODEL_COMPARISON_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(MODEL_COMPARISON_CSV_PATH)


def classify_risk(probability: float) -> str:
    """Map churn probability to Low, Medium, or High risk tier."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= LOW_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def validate_single_customer(record: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Validate a single customer record and return ordered DataFrame + warnings."""
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in FEATURE_COLUMNS if c not in record]
    if missing:
        raise ValueError(f"Missing required customer fields: {', '.join(missing)}")

    # Coerce and validate numeric inputs
    try:
        tenure = int(record["tenure"])
        monthly = float(record["MonthlyCharges"])
        total = float(record["TotalCharges"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Tenure, Monthly Charges, and Total Charges must be valid numbers.") from exc

    if tenure < 0 or tenure > 120:
        errors.append("Tenure must be between 0 and 120 months.")
    if monthly <= 0 or monthly > 500:
        errors.append("Monthly Charges must be greater than $0 and at most $500.")
    if total < 0 or total > 50000:
        errors.append("Total Charges must be between $0 and $50,000.")
    if record["SeniorCitizen"] not in (0, 1):
        errors.append("Senior Citizen must be Yes (1) or No (0).")

    if errors:
        raise ValueError(" ".join(errors))

    cleaned = dict(record)
    cleaned["tenure"] = tenure
    cleaned["MonthlyCharges"] = round(monthly, 2)
    cleaned["TotalCharges"] = round(total, 2)

    # Logical consistency checks with clear user-facing adjustments
    if cleaned["PhoneService"] == "No" and cleaned["MultipleLines"] != "No phone service":
        cleaned["MultipleLines"] = "No phone service"
        warnings.append("Multiple Lines was set to 'No phone service' because Phone Service is No.")
    elif cleaned["PhoneService"] == "Yes" and cleaned["MultipleLines"] == "No phone service":
        cleaned["MultipleLines"] = "No"
        warnings.append("Multiple Lines was set to 'No' because Phone Service is Yes.")

    if cleaned["InternetService"] == "No":
        adjusted = False
        for col in INTERNET_ADDON_COLUMNS:
            if cleaned[col] != "No internet service":
                cleaned[col] = "No internet service"
                adjusted = True
        if adjusted:
            warnings.append(
                "Internet add-on services were set to 'No internet service' because Internet Service is No."
            )
    else:
        adjusted = False
        for col in INTERNET_ADDON_COLUMNS:
            if cleaned[col] == "No internet service":
                cleaned[col] = "No"
                adjusted = True
        if adjusted:
            warnings.append(
                "Internet add-on services cannot be 'No internet service' when Internet Service is active; adjusted to 'No'."
            )

    if tenure == 0 and total > 0:
        warnings.append(
            "Tenure is 0 months with non-zero Total Charges; double-check billing inputs if unexpected."
        )
    elif tenure > 0 and total == 0:
        warnings.append(
            "Total Charges is $0 for a customer with tenure > 0 months; consider verifying billing history."
        )

    df = pd.DataFrame([cleaned])[FEATURE_COLUMNS]
    return df, warnings


def predict_customers(model: Any, features_df: pd.DataFrame) -> pd.DataFrame:
    """Run churn prediction using the saved complete pipeline (no manual scaling/encoding)."""
    ordered = features_df[FEATURE_COLUMNS].copy()
    preds = model.predict(ordered)
    probs = model.predict_proba(ordered)[:, 1]
    risk_levels = [classify_risk(float(p)) for p in probs]

    return pd.DataFrame(
        {
            "Predicted_Churn": np.where(preds == 1, "Yes", "No"),
            "Predicted_Label": preds.astype(int),
            "Churn_Probability": np.round(probs.astype(float), 4),
            "Churn_Probability_Pct": np.round(probs.astype(float) * 100, 2),
            "Risk_Level": risk_levels,
        },
        index=features_df.index,
    )


def validate_batch_csv(uploaded_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None, list[str]]:
    """Validate and safely prepare an uploaded CSV for batch prediction.

    Returns (model_input_df, customer_ids_or_none, info_warnings).
    Raises ValueError with clear end-user messages when invalid.
    """
    if uploaded_df is None or uploaded_df.empty:
        raise ValueError("The uploaded CSV file is empty. Please upload a file containing customer records.")

    # Normalize accidental whitespace around header names
    df = uploaded_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "The uploaded CSV is missing required column(s): " + ", ".join(missing_cols)
        )

    warnings: list[str] = []

    # Preserve customerID / CustomerID for reporting without passing it to the model
    id_col = None
    for candidate in ("customerID", "CustomerID"):
        if candidate in df.columns:
            id_col = candidate
            break
    customer_ids = df[id_col].astype(str).copy() if id_col else None

    if TARGET_COLUMN in df.columns:
        warnings.append(
            "Detected an existing 'Churn' column in the uploaded file; it was ignored during prediction."
        )

    model_input = df[FEATURE_COLUMNS].copy()

    # Coerce text whitespace safely; leave nulls for pipeline SimpleImputer
    for col in CATEGORICAL_COLUMNS:
        if model_input[col].notna().any():
            cleaned_s = model_input[col].where(
                model_input[col].isna(), model_input[col].astype(str).str.strip()
            )
            cleaned_s = cleaned_s.replace("", np.nan)
            model_input[col] = cleaned_s
        null_cnt = int(model_input[col].isna().sum())
        if null_cnt > 0:
            warnings.append(
                f"Column '{col}' has {null_cnt} missing value(s); the pipeline will impute them safely."
            )

    # Safely parse numeric columns and SeniorCitizen
    for col in NUMERICAL_COLUMNS:
        coerced = pd.to_numeric(model_input[col], errors="coerce")
        if (coerced < 0).any():
            neg_cnt = int((coerced < 0).sum())
            coerced = coerced.mask(coerced < 0, np.nan)
            warnings.append(
                f"Column '{col}' had {neg_cnt} negative value(s); treated as missing for safe imputation."
            )
        null_cnt = int(coerced.isna().sum())
        if null_cnt > 0:
            warnings.append(
                f"Column '{col}' has {null_cnt} missing or non-numeric value(s); the pipeline will impute them safely."
            )
        model_input[col] = coerced

    # Accept Yes/No or 1/0 for SeniorCitizen in uploaded CSVs
    sc = model_input["SeniorCitizen"]
    if not pd.api.types.is_numeric_dtype(sc):
        sc_str = sc.astype(str).str.strip().str.lower()
        sc = sc_str.map({"1": 1, "yes": 1, "true": 1, "0": 0, "no": 0, "false": 0})
    else:
        sc = pd.to_numeric(sc, errors="coerce")
        sc = sc.where(sc.isin([0, 1]), np.nan)
    sc_nulls = int(sc.isna().sum())
    if sc_nulls > 0:
        warnings.append(
            f"Column 'SeniorCitizen' has {sc_nulls} missing/invalid value(s); the pipeline will impute them safely."
        )
    model_input["SeniorCitizen"] = sc

    # Preserve column order strictly
    model_input = model_input[FEATURE_COLUMNS]
    return model_input, customer_ids, warnings


@st.cache_data(show_spinner=False)
def score_reference_dataset() -> pd.DataFrame:
    """Score the cleaned reference dataset using the cached trained model pipeline."""
    df = load_cleaned_dataset()
    model = load_model_pipeline()
    preds = predict_customers(model, df[FEATURE_COLUMNS])
    return pd.concat([df, preds], axis=1)


def get_feature_importance_tables(model: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract encoded and original-feature aggregated importances from Random Forest."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]
    importances = np.asarray(classifier.feature_importances_, dtype=float)

    encoded_df = pd.DataFrame(
        {"encoded_feature": feature_names, "importance": importances}
    )

    def map_to_original(enc_name: str) -> str:
        # Strip ColumnTransformer prefix ("num__", "cat__", "bin__")
        stripped = enc_name.split("__", 1)[-1]
        for orig in sorted(FEATURE_COLUMNS, key=len, reverse=True):
            if stripped == orig or stripped.startswith(orig + "_"):
                return orig
        return stripped

    encoded_df["original_feature"] = encoded_df["encoded_feature"].map(map_to_original)
    encoded_df["display_name"] = encoded_df["encoded_feature"].str.replace(
        r"^(num|cat|bin)__", "", regex=True
    )
    encoded_df = encoded_df.sort_values("importance", ascending=False).reset_index(drop=True)

    grouped_df = (
        encoded_df.groupby("original_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    grouped_df["importance_pct"] = (grouped_df["importance"] / grouped_df["importance"].sum() * 100).round(2)
    encoded_df["importance_pct"] = (encoded_df["importance"] / encoded_df["importance"].sum() * 100).round(2)
    return encoded_df, grouped_df
