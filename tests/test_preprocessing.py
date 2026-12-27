"""Validation tests for Step 5 feature preprocessing and train-test split."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.data.cleaning import (
    BINARY_FLAG_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERICAL_COLUMNS,
)
from src.preprocessing import (
    build_preprocessing_pipeline,
    fit_transform_train_test,
    load_cleaned_data,
    prepare_features_and_target,
    split_data,
)


class TestPreprocessingAndSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_cleaned_data()
        cls.X, cls.y = prepare_features_and_target(cls.df)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_data(cls.X, cls.y)
        (
            cls.X_train_proc,
            cls.X_test_proc,
            cls.preprocessor,
            cls.feature_names,
        ) = fit_transform_train_test(cls.X_train, cls.X_test)

    def test_split_proportions_and_disjointness(self) -> None:
        self.assertEqual(len(self.X_train), 5634)
        self.assertEqual(len(self.X_test), 1409)
        self.assertEqual(len(self.X_train) + len(self.X_test), len(self.df))
        self.assertEqual(len(self.X_train.index.intersection(self.X_test.index)), 0)

    def test_stratification_preserves_churn_rate(self) -> None:
        overall_rate = self.y.mean()
        train_rate = self.y_train.mean()
        test_rate = self.y_test.mean()
        self.assertAlmostEqual(train_rate, overall_rate, places=3)
        self.assertAlmostEqual(test_rate, overall_rate, places=3)

    def test_reproducibility_with_random_state(self) -> None:
        X_tr2, X_te2, y_tr2, y_te2 = split_data(self.X, self.y)
        self.assertTrue(self.X_train.index.equals(X_tr2.index))
        self.assertTrue(self.X_test.index.equals(X_te2.index))
        self.assertTrue(self.y_train.equals(y_tr2))
        self.assertTrue(self.y_test.equals(y_te2))

    def test_feature_groups_and_id_exclusion(self) -> None:
        self.assertEqual(len(NUMERICAL_COLUMNS), 3)
        self.assertEqual(len(BINARY_FLAG_COLUMNS), 1)
        self.assertEqual(len(CATEGORICAL_COLUMNS), 15)
        self.assertNotIn("customerID", self.X.columns)
        self.assertNotIn("CustomerID", self.X.columns)
        self.assertNotIn("Churn", self.X.columns)

        # Verify raw-like DataFrame with customerID is handled safely.
        with_id = self.df.copy()
        with_id["CustomerID"] = "0000-TEST"
        X_clean, _ = prepare_features_and_target(with_id)
        self.assertEqual(list(X_clean.columns), list(self.X.columns))

    def test_pipeline_is_unfitted_by_default(self) -> None:
        fresh = build_preprocessing_pipeline()
        with self.assertRaises(NotFittedError):
            check_is_fitted(fresh)

    def test_no_leakage_scaler_fitted_only_on_train(self) -> None:
        scaler = self.preprocessor.named_transformers_["num"].named_steps["scaler"]
        expected_train_means = self.X_train[NUMERICAL_COLUMNS].mean().to_numpy()
        full_means = self.X[NUMERICAL_COLUMNS].mean().to_numpy()

        np.testing.assert_allclose(scaler.mean_, expected_train_means, rtol=1e-6)
        self.assertFalse(np.allclose(scaler.mean_, full_means, rtol=1e-4))

    def test_transformed_outputs_clean_and_consistent(self) -> None:
        self.assertEqual(list(self.X_train_proc.columns), list(self.X_test_proc.columns))
        self.assertEqual(list(self.X_train_proc.columns), self.feature_names)
        self.assertEqual(self.X_train_proc.shape[1], self.X_test_proc.shape[1])
        self.assertEqual(int(self.X_train_proc.isna().sum().sum()), 0)
        self.assertEqual(int(self.X_test_proc.isna().sum().sum()), 0)
        self.assertEqual(int(np.isinf(self.X_train_proc.to_numpy()).sum()), 0)
        self.assertEqual(int(np.isinf(self.X_test_proc.to_numpy()).sum()), 0)

    def test_handles_missing_and_unseen_values_at_transform(self) -> None:
        sample = self.X_test.iloc[:2].copy()
        sample.iloc[0, sample.columns.get_loc("TotalCharges")] = np.nan
        sample.iloc[0, sample.columns.get_loc("Contract")] = "Five year"
        sample.iloc[1, sample.columns.get_loc("PaymentMethod")] = np.nan

        transformed = self.preprocessor.transform(sample)
        self.assertEqual(transformed.shape, (2, len(self.feature_names)))
        self.assertFalse(np.isnan(transformed).any())

    def test_column_transformer_ignores_id_column_directly(self) -> None:
        sample_with_id = self.X_test.iloc[:3].copy()
        sample_with_id["CustomerID"] = ["A-1", "B-2", "C-3"]
        transformed = self.preprocessor.transform(sample_with_id)
        self.assertEqual(transformed.shape, (3, len(self.feature_names)))


if __name__ == "__main__":
    unittest.main()
