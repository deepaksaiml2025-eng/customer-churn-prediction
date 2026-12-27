# Feature Engineering & Train-Test Split Summary Report

**Project:** Customer Churn Prediction & Retention Analytics  
**Step:** 5 — Feature Engineering and Train-Test Split  
**Source Dataset:** `dataset/cleaned_customer_churn.csv` *(read-only; raw CSV also untouched)*  
**Implementation:** [src/preprocessing.py](file:///d:/Customer-Churn-Prediction/src/preprocessing.py) *(reusing [src/data/cleaning.py](file:///d:/Customer-Churn-Prediction/src/data/cleaning.py) and [src/data/preprocessing.py](file:///d:/Customer-Churn-Prediction/src/data/preprocessing.py))*  
**Validation Tests:** [tests/test_preprocessing.py](file:///d:/Customer-Churn-Prediction/tests/test_preprocessing.py)

> **Scope & Leakage Guarantee:** No machine learning models were trained, no original or cleaned CSV files were modified, and no transformers or resampling (SMOTE) were fitted on test data or the full dataset.

---

## 1. Feature Classification

| Group | Count | Columns |
| :--- | ---: | :--- |
| **Numerical (continuous)** | **3** | `tenure`, `MonthlyCharges`, `TotalCharges` |
| **Binary flag** | **1** | `SeniorCitizen` *(already `0`/`1`; kept unscaled)* |
| **Categorical** | **15** | `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` |
| **Excluded identifier** | — | `customerID` / `CustomerID` *(defensively ignored via `prepare_features_and_target` and `remainder="drop"`)* |
| **Target (`y`)** | **1** | `Churn` (`0` = Retained, `1` = Churned) |
| **Total raw input features (`X`)** | **19** | `3` numerical + `1` binary flag + `15` categorical |
| **Total transformed features** | **45** | `3` scaled numeric + `41` one-hot categorical + `1` binary flag |

---

## 2. Preprocessing Pipeline (`ColumnTransformer`)

Built via `build_preprocessing_pipeline()` in [src/preprocessing.py](file:///d:/Customer-Churn-Prediction/src/preprocessing.py):

| Branch | Columns | Steps | Purpose |
| :--- | :--- | :--- | :--- |
| `num` | `tenure`, `MonthlyCharges`, `TotalCharges` | `SimpleImputer(strategy="median")` → `StandardScaler()` | Handles any unseen nulls and puts continuous features on zero-mean, unit-variance scale |
| `cat` | 15 categorical columns | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | Encodes categories without ordinal assumptions; safely handles unseen categories at inference |
| `bin` | `SeniorCitizen` | `SimpleImputer(strategy="most_frequent")` | Preserves clean `0`/`1` indicator without unnecessary scaling |
| `remainder` | Any extra columns (e.g., `customerID`) | `"drop"` | Ensures identifier columns never leak into model matrices |

### Leakage Prevention
- `build_preprocessing_pipeline()` always returns an **unfitted** `ColumnTransformer`.
- `fit_transform_train_test()` calls `.fit_transform(X_train)` **only** on the training split and `.transform(X_test)` on the test split.
- Feature names are preserved deterministically via `get_feature_names_out()` (e.g., `num__tenure`, `num__MonthlyCharges`, `cat__Contract_Month-to-month`, `bin__SeniorCitizen`).
- `prepare_features_and_target()` supports both the cleaned schema and original raw-like input columns (drops `customerID`/`CustomerID` if present and coerces non-numeric `TotalCharges`).

---

## 3. Stratified Train-Test Split (80% / 20%)

Configured with `test_size=0.20`, `stratify=y`, and `random_state=42`:

| Split | Samples | Share | Retained (`0`) | Churned (`1`) | Churn Rate | Neg : Pos Ratio | Processed Shape |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Training Set** | **5,634** | 80.0% | 4,139 | 1,495 | **26.54%** | `2.77 : 1` | `(5634, 45)` |
| **Testing Set** | **1,409** | 20.0% | 1,035 | 374 | **26.54%** | `2.77 : 1` | `(1409, 45)` |
| **Total** | **7,043** | 100.0% | 5,174 | 1,869 | **26.54%** | `2.77 : 1` | — |

- **Index overlap between train & test:** `0`
- **Nulls / Infs after transform:** `0 / 0` (train) and `0 / 0` (test)

---

## 4. Class Imbalance Strategy (Training Set)

- The training set mirrors the dataset's moderate **`2.77 : 1`** imbalance (`73.46%` retained vs. `26.54%` churned).
- **Recommended first approach for Step 6 (Modeling):**
  - Use **`class_weight="balanced"`** for Scikit-learn classifiers (e.g., Logistic Regression, Random Forest).
  - Use **`scale_pos_weight = 2.77`** (computed strictly from `y_train`) for XGBoost.
- **SMOTE policy:** SMOTE was **not** applied to the full dataset or before splitting. If SMOTE is benchmarked later, it must be placed **strictly inside the training pipeline** (e.g., `imblearn.pipeline.Pipeline` during cross-validation on `X_train`/`y_train` only) so test metrics remain unbiased.

---

## 5. Validation Checks

Unit tests in [tests/test_preprocessing.py](file:///d:/Customer-Churn-Prediction/tests/test_preprocessing.py) verify:
1. Exact 80/20 split counts (`5,634` / `1,409`) and zero index overlap.
2. Stratification preserves churn rate across both splits.
3. Reproducibility with `random_state=42`.
4. Feature group counts and defensive `customerID` / `CustomerID` exclusion.
5. `build_preprocessing_pipeline()` returns an unfitted transformer.
6. Zero data leakage (`scaler.mean_` matches `X_train` means, not full-dataset means).
7. Clean transformed matrices (`0` NaNs, `0` Infs, identical feature names & column order).
8. Graceful handling of unseen categorical values and missing values at `.transform()` time.
9. Direct `ColumnTransformer.transform()` drops extra `CustomerID` columns safely.
