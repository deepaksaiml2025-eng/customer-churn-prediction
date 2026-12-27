"""Leak-free scikit-learn preprocessing blueprint and class-imbalance utilities.

IMPORTANT:
- Nothing in this module fits transformers on the full dataset.
- Call ``build_preprocessor().fit_transform(X_train)`` ONLY AFTER performing
  a stratified train-test split in the modeling stage.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.cleaning import (
    BINARY_FLAG_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
)


def build_preprocessor(
    numerical_cols: list[str] = NUMERICAL_COLUMNS,
    categorical_cols: list[str] = CATEGORICAL_COLUMNS,
    binary_flag_cols: list[str] = BINARY_FLAG_COLUMNS,
) -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer for churn modeling pipelines.

    - Numerical columns (tenure, MonthlyCharges, TotalCharges):
      Median imputation followed by StandardScaler.
    - Categorical columns (15 string attributes):
      Most-frequent imputation followed by OneHotEncoder(handle_unknown="ignore").
    - Binary flag columns (SeniorCitizen, already 0/1):
      Most-frequent imputation only (kept in binary 0/1 scale).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_cols),
            ("cat", categorical_pipeline, categorical_cols),
            ("bin", binary_pipeline, binary_flag_cols),
        ],
        remainder="drop",
    )


def analyze_class_imbalance(y: pd.Series) -> dict[str, Any]:
    """Compute churn class distribution and imbalance metrics (read-only)."""
    counts = y.value_counts().sort_index()
    neg = int(counts.get(0, 0))
    pos = int(counts.get(1, 0))
    total = neg + pos
    ratio = round(neg / pos, 2) if pos > 0 else float("inf")
    return {
        "total": total,
        "retained_0_count": neg,
        "retained_0_pct": round(neg / total * 100, 2) if total else 0.0,
        "churned_1_count": pos,
        "churned_1_pct": round(pos / total * 100, 2) if total else 0.0,
        "imbalance_ratio_neg_to_pos": ratio,
        "suggested_scale_pos_weight": ratio,
    }
