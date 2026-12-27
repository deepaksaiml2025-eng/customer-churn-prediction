"""Data cleaning, validation, and feature/target separation utilities.

Preserves the raw CSV untouched and produces a validated, leak-free cleaned
dataset ready for train-test splitting in the modeling stage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "cleaned_customer_churn.csv"

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
TARGET_MAPPING = {"No": 0, "Yes": 1}

NUMERICAL_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_FLAG_COLUMNS = ["SeniorCitizen"]
CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS = BINARY_FLAG_COLUMNS + NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV without modifying it."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw customer churn data and return (cleaned_df, audit_report).

    Does not mutate ``raw_df`` and performs no fitting of scalers/encoders.
    """
    df = raw_df.copy()
    audit: dict[str, Any] = {
        "raw_shape": raw_df.shape,
        "exact_duplicates_with_id": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
    }

    # Drop any exact duplicate rows (with customerID included) if present.
    if audit["exact_duplicates_with_id"] > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Strip whitespace across all non-numeric columns before parsing/mapping.
    trimmed_changes: dict[str, int] = {}
    for col in df.select_dtypes(exclude="number").columns:
        raw_series = df[col].astype(str)
        stripped = raw_series.str.strip()
        changed = int((raw_series != stripped).sum())
        if changed > 0:
            trimmed_changes[col] = changed
        df[col] = stripped.where(df[col].notna(), other=pd.NA)
    audit["trimmed_whitespace_counts"] = trimmed_changes

    # Convert TotalCharges from string to numeric float64.
    total_charges_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_tc_mask = total_charges_num.isna()
    tenure_zero_mask = df["tenure"] == 0
    audit["total_charges_missing_before"] = int(missing_tc_mask.sum())
    audit["total_charges_missing_with_tenure_zero"] = int(
        (missing_tc_mask & tenure_zero_mask).sum()
    )

    # Impute semantically exact 0.0 for new customers (tenure == 0).
    if not (missing_tc_mask == tenure_zero_mask).all():
        unexpected = int((missing_tc_mask & ~tenure_zero_mask).sum())
        raise ValueError(
            f"Found {unexpected} missing TotalCharges values with tenure != 0; "
            "review before imputing."
        )
    df["TotalCharges"] = total_charges_num.fillna(0.0).astype("float64")
    audit["total_charges_imputed_zero"] = int(missing_tc_mask.sum())

    # Validate logical consistency of structural "No service" categories.
    phone_consistent = bool(
        ((df["PhoneService"] == "No") == (df["MultipleLines"] == "No phone service")).all()
    )
    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    internet_consistent = all(
        bool(((df["InternetService"] == "No") == (df[c] == "No internet service")).all())
        for c in addon_cols
    )
    audit["phone_service_consistent"] = phone_consistent
    audit["internet_service_consistent"] = internet_consistent

    # Convert target Churn from {"No", "Yes"} to binary {0, 1}.
    unmapped_churn = set(df[TARGET_COLUMN].dropna().unique()) - set(TARGET_MAPPING.keys())
    if unmapped_churn:
        raise ValueError(f"Unexpected values in {TARGET_COLUMN}: {sorted(unmapped_churn)}")
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(TARGET_MAPPING).astype("int64")

    # Remove unique identifier column from predictive dataset.
    df = df.drop(columns=[ID_COLUMN])

    # Audit post-ID-removal identical records without dropping valid customers.
    audit["identical_rows_after_dropping_id"] = int(df.duplicated().sum())
    audit["rows_in_identical_groups_after_dropping_id"] = int(
        df.duplicated(keep=False).sum()
    )

    # Reorder columns deterministically: features first, target last.
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # Validate categorical consistency (unique values summary).
    audit["unique_categorical_values"] = {
        col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLUMNS
    }
    audit["cleaned_shape"] = df.shape
    return df, audit


def validate_cleaned_data(df: pd.DataFrame) -> None:
    """Run strict data-integrity checks on the cleaned dataset before saving."""
    expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    assert list(df.columns) == expected_cols, "Column list or order mismatch."
    assert ID_COLUMN not in df.columns, f"{ID_COLUMN} must be removed."
    assert int(df.isna().sum().sum()) == 0, "Cleaned dataset contains missing values."
    assert pd.api.types.is_float_dtype(df["TotalCharges"]), "TotalCharges must be float."
    assert pd.api.types.is_integer_dtype(df[TARGET_COLUMN]), "Churn must be integer."
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}, "Churn must contain only {0, 1}."
    assert set(df["SeniorCitizen"].unique()) == {0, 1}, "SeniorCitizen must be {0, 1}."
    for col in NUMERICAL_COLUMNS:
        assert (df[col] >= 0).all(), f"Negative values detected in {col}."


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input feature matrix X and binary target vector y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def save_cleaned_data(df: pd.DataFrame, path: Path = CLEANED_DATA_PATH) -> Path:
    """Validate and save the cleaned dataset to CSV without an index column."""
    validate_cleaned_data(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main() -> None:
    raw_df = load_raw_data()
    cleaned_df, audit = clean_data(raw_df)
    out_path = save_cleaned_data(cleaned_df)
    X, y = split_features_target(cleaned_df)

    # Confirm round-trip readability from disk.
    reloaded = pd.read_csv(out_path)
    validate_cleaned_data(reloaded)

    print(f"Saved cleaned dataset to: {out_path}")
    print(f"Raw shape               : {audit['raw_shape']}")
    print(f"Cleaned shape           : {audit['cleaned_shape']}")
    print(f"Features (X) shape      : {X.shape}")
    print(f"Target (y) shape        : {y.shape}")
    print(f"Exact dups (with ID)    : {audit['exact_duplicates_with_id']}")
    print(f"Duplicate customerIDs   : {audit['duplicate_customer_ids']}")
    print(f"Identical post-ID rows  : {audit['identical_rows_after_dropping_id']} (in {audit['rows_in_identical_groups_after_dropping_id']} rows — kept as distinct tenure=1 customers)")
    print(f"Trimmed whitespace      : {audit['trimmed_whitespace_counts']}")
    print(f"TotalCharges imputed 0  : {audit['total_charges_imputed_zero']} (all tenure == 0)")
    print(f"Phone logic consistent  : {audit['phone_service_consistent']}")
    print(f"Internet logic OK       : {audit['internet_service_consistent']}")
    print(f"Target distribution     : {y.value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
