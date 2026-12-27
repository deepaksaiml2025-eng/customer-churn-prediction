"""Reusable feature preprocessing pipeline and stratified train-test split.

Builds on the cleaned dataset (``dataset/cleaned_customer_churn.csv``) and
exposes leak-free utilities for Step 5 (Feature Engineering & Train-Test Split)
and downstream model training / Streamlit inference.

IMPORTANT:
- No machine learning models are trained in this module.
- Scalers, imputers, and encoders are fitted ONLY on ``X_train``.
- SMOTE is never applied to the complete dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

from src.data.cleaning import (
    BINARY_FLAG_COLUMNS,
    CATEGORICAL_COLUMNS,
    CLEANED_DATA_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERICAL_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
)
from src.data.preprocessing import analyze_class_imbalance, build_preprocessor

TEST_SIZE = 0.20
RANDOM_STATE = 42
IGNORED_ID_COLUMNS = (ID_COLUMN, "CustomerID")


def load_cleaned_data(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the validated cleaned customer churn dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at: {path}")
    return pd.read_csv(path)


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate X and y while excluding identifier columns defensively.

    Handles both the cleaned schema (no ID column) and raw-like DataFrames
    that still contain ``customerID`` or ``CustomerID`` or string ``TotalCharges``.
    Does not mutate ``df``.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    working = df.copy()
    id_cols_present = [c for c in IGNORED_ID_COLUMNS if c in working.columns]
    if id_cols_present:
        working = working.drop(columns=id_cols_present)

    # Coerce TotalCharges defensively in case original raw-like input is supplied.
    if "TotalCharges" in working.columns and not pd.api.types.is_numeric_dtype(
        working["TotalCharges"]
    ):
        working["TotalCharges"] = pd.to_numeric(working["TotalCharges"], errors="coerce")

    y = working[target_col].copy()
    X = working[FEATURE_COLUMNS].copy()
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible stratified train-test split (default 80/20)."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessing_pipeline(
    numerical_cols: list[str] = NUMERICAL_COLUMNS,
    categorical_cols: list[str] = CATEGORICAL_COLUMNS,
    binary_flag_cols: list[str] = BINARY_FLAG_COLUMNS,
) -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer supporting original input columns.

    - Numerical (3): SimpleImputer(median) -> StandardScaler()
    - Categorical (15): SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')
    - Binary flag (1, SeniorCitizen): SimpleImputer(most_frequent)
    - remainder='drop' safely ignores identifier columns like customerID/CustomerID.
    """
    return build_preprocessor(
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        binary_flag_cols=binary_flag_cols,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean output feature names from a fitted ColumnTransformer."""
    raw_names = preprocessor.get_feature_names_out()
    return [str(name) for name in raw_names]


def fit_transform_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, ColumnTransformer, list[str]]:
    """Fit preprocessor ONLY on X_train and transform both splits into DataFrames."""
    if preprocessor is None:
        preprocessor = build_preprocessing_pipeline()

    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)
    feature_names = get_transformed_feature_names(preprocessor)

    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)
    return X_train_df, X_test_df, preprocessor, feature_names


def summarize_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_processed: pd.DataFrame,
    X_test_processed: pd.DataFrame,
) -> dict[str, Any]:
    """Return a structured summary of split sizes, imbalance, and transformed shapes."""
    return {
        "n_numerical_features": len(NUMERICAL_COLUMNS),
        "numerical_features": list(NUMERICAL_COLUMNS),
        "n_binary_flag_features": len(BINARY_FLAG_COLUMNS),
        "binary_flag_features": list(BINARY_FLAG_COLUMNS),
        "n_categorical_features": len(CATEGORICAL_COLUMNS),
        "categorical_features": list(CATEGORICAL_COLUMNS),
        "n_raw_input_features": X_train.shape[1],
        "n_transformed_features": X_train_processed.shape[1],
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_shape_processed": X_train_processed.shape,
        "test_shape_processed": X_test_processed.shape,
        "train_churn_distribution": analyze_class_imbalance(y_train),
        "test_churn_distribution": analyze_class_imbalance(y_test),
        "train_nulls_after_transform": int(X_train_processed.isna().sum().sum()),
        "test_nulls_after_transform": int(X_test_processed.isna().sum().sum()),
        "train_inf_after_transform": int(np.isinf(X_train_processed.to_numpy()).sum()),
        "test_inf_after_transform": int(np.isinf(X_test_processed.to_numpy()).sum()),
        "index_overlap": int(len(X_train.index.intersection(X_test.index))),
    }


def main() -> None:
    df = load_cleaned_data()
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train_proc, X_test_proc, preprocessor, feature_names = fit_transform_train_test(
        X_train, X_test
    )
    summary = summarize_split(X_train, X_test, y_train, y_test, X_train_proc, X_test_proc)

    print(f"Project root            : {PROJECT_ROOT}")
    print(f"Source dataset          : {CLEANED_DATA_PATH}")
    print(f"Numerical features      : {summary['n_numerical_features']} {summary['numerical_features']}")
    print(f"Binary flag features    : {summary['n_binary_flag_features']} {summary['binary_flag_features']}")
    print(f"Categorical features    : {summary['n_categorical_features']}")
    print(f"Raw input features (X)  : {summary['n_raw_input_features']}")
    print(f"Transformed features    : {summary['n_transformed_features']}")
    print(f"Train samples (80%)     : {summary['train_samples']:,} -> processed shape {summary['train_shape_processed']}")
    print(f"Test samples  (20%)     : {summary['test_samples']:,} -> processed shape {summary['test_shape_processed']}")
    print(f"Train/Test index overlap: {summary['index_overlap']}")
    print(f"Train nulls / infs      : {summary['train_nulls_after_transform']} / {summary['train_inf_after_transform']}")
    print(f"Test nulls / infs       : {summary['test_nulls_after_transform']} / {summary['test_inf_after_transform']}")
    print(f"Train churn distribution: {summary['train_churn_distribution']}")
    print(f"Test churn distribution : {summary['test_churn_distribution']}")
    print(f"Pipeline transformers   : {[t[0] for t in preprocessor.transformers_]}")
    print("First 10 transformed feature names:")
    for name in feature_names[:10]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
