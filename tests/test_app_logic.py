"""Comprehensive validation tests for Streamlit app helpers and model inference."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.components.data_loader import (
    FEATURE_COLUMNS,
    classify_risk,
    get_feature_importance_tables,
    load_cleaned_dataset,
    load_model_pipeline,
    predict_customers,
    validate_batch_csv,
    validate_single_customer,
)


def _sample_high_risk() -> dict:
    return {
        "SeniorCitizen": 1,
        "tenure": 1,
        "MonthlyCharges": 85.0,
        "TotalCharges": 85.0,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }


def _sample_low_risk() -> dict:
    return {
        "SeniorCitizen": 0,
        "tenure": 65,
        "MonthlyCharges": 24.5,
        "TotalCharges": 1592.5,
        "gender": "Male",
        "Partner": "Yes",
        "Dependents": "Yes",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
    }


class TestAppLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model_pipeline()
        cls.df = load_cleaned_dataset()

    def test_model_loads_as_pipeline(self) -> None:
        self.assertIn("preprocessor", self.model.named_steps)
        self.assertIn("classifier", self.model.named_steps)

    def test_individual_predictions_and_risk_tiers(self) -> None:
        high_df, high_warns = validate_single_customer(_sample_high_risk())
        low_df, low_warns = validate_single_customer(_sample_low_risk())
        self.assertEqual(high_warns, [])
        self.assertEqual(low_warns, [])

        high_res = predict_customers(self.model, high_df).iloc[0]
        low_res = predict_customers(self.model, low_df).iloc[0]

        self.assertEqual(high_res["Predicted_Churn"], "Yes")
        self.assertGreater(high_res["Churn_Probability"], 0.65)
        self.assertEqual(high_res["Risk_Level"], "High")

        self.assertEqual(low_res["Predicted_Churn"], "No")
        self.assertLess(low_res["Churn_Probability"], 0.35)
        self.assertEqual(low_res["Risk_Level"], "Low")

    def test_risk_thresholds(self) -> None:
        self.assertEqual(classify_risk(0.10), "Low")
        self.assertEqual(classify_risk(0.35), "Medium")
        self.assertEqual(classify_risk(0.6499), "Medium")
        self.assertEqual(classify_risk(0.65), "High")
        self.assertEqual(classify_risk(0.99), "High")

    def test_invalid_single_customer_rejected(self) -> None:
        bad = _sample_high_risk()
        bad["tenure"] = -5
        with self.assertRaises(ValueError):
            validate_single_customer(bad)

        bad2 = _sample_high_risk()
        bad2["MonthlyCharges"] = 0
        with self.assertRaises(ValueError):
            validate_single_customer(bad2)

        bad3 = _sample_high_risk()
        del bad3["Contract"]
        with self.assertRaises(ValueError):
            validate_single_customer(bad3)

    def test_logical_consistency_adjustments(self) -> None:
        rec = _sample_high_risk()
        rec["PhoneService"] = "No"
        rec["MultipleLines"] = "Yes"
        rec["InternetService"] = "No"
        rec["OnlineSecurity"] = "Yes"
        df, warnings = validate_single_customer(rec)
        self.assertEqual(df.iloc[0]["MultipleLines"], "No phone service")
        self.assertEqual(df.iloc[0]["OnlineSecurity"], "No internet service")
        self.assertGreaterEqual(len(warnings), 2)

    def test_batch_csv_valid_and_missing_values(self) -> None:
        sample = self.df.head(10).copy()
        sample.insert(0, "customerID", [f"C-{i}" for i in range(10)])
        sample.loc[0, "TotalCharges"] = np.nan
        sample.loc[1, "Contract"] = ""
        sample["SeniorCitizen"] = sample["SeniorCitizen"].map({0: "No", 1: "Yes"})

        model_input, cids, warnings = validate_batch_csv(sample)
        self.assertEqual(list(model_input.columns), FEATURE_COLUMNS)
        self.assertEqual(len(cids), 10)
        self.assertGreaterEqual(len(warnings), 2)

        preds = predict_customers(self.model, model_input)
        self.assertEqual(len(preds), 10)
        self.assertFalse(preds["Churn_Probability"].isna().any())

    def test_batch_csv_rejects_empty_and_missing_columns(self) -> None:
        with self.assertRaises(ValueError):
            validate_batch_csv(pd.DataFrame())

        bad_cols = self.df.drop(columns=["Contract", "MonthlyCharges"]).head(5)
        with self.assertRaises(ValueError) as ctx:
            validate_batch_csv(bad_cols)
        self.assertIn("Contract", str(ctx.exception))
        self.assertIn("MonthlyCharges", str(ctx.exception))

    def test_feature_importance_tables(self) -> None:
        enc_df, grp_df = get_feature_importance_tables(self.model)
        self.assertEqual(len(enc_df), 45)
        self.assertEqual(len(grp_df), 19)
        self.assertAlmostEqual(float(grp_df["importance_pct"].sum()), 100.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
