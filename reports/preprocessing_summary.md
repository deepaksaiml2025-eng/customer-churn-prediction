# Data Cleaning & Preprocessing Summary Report

**Project:** Customer Churn Prediction & Retention Analytics  
**Step:** 4 — Data Cleaning and Preprocessing  
**Raw Input:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` *(untouched; SHA-256 unchanged)*  
**Cleaned Output:** `dataset/cleaned_customer_churn.csv`  
**Reusable Modules:**
- [src/data/cleaning.py](file:///d:/Customer-Churn-Prediction/src/data/cleaning.py)
- [src/data/preprocessing.py](file:///d:/Customer-Churn-Prediction/src/data/preprocessing.py)

> **Leakage guarantee:** No scalers, encoders, imputers, or resampling techniques (SMOTE) were fitted or applied to the full dataset. `src/data/preprocessing.py` exposes an **unfitted** `ColumnTransformer` blueprint to be fitted strictly on `X_train` after a stratified train-test split in Step 5. No models were trained.

---

## 1. Dataset Dimensions

| Artifact | Rows | Columns | Notes |
| :--- | ---: | ---: | :--- |
| Raw dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) | 7,043 | 21 | Unmodified original CSV |
| Cleaned dataset (`dataset/cleaned_customer_churn.csv`) | **7,043** | **20** | `customerID` dropped; `TotalCharges` float64; `Churn` int64 (`0`/`1`) |
| Input features (`X`) | 7,043 | **19** | All predictive features retained |
| Target variable (`y` = `Churn`) | 7,043 | **1** | Binary integer (`No = 0`, `Yes = 1`) |

---

## 2. Cleaning Operations Performed

1. **Preserved Raw Data:** Loaded `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` read-only and worked on a copy.
2. **Whitespace Trimming:** Stripped leading/trailing whitespace across all text columns. Only `TotalCharges` contained whitespace-only strings (`11` cells); no other column required trimming.
3. **`TotalCharges` Conversion & Missing-Value Handling:**
   - Converted `TotalCharges` from text (`str`) to numeric `float64`.
   - Verified that **all 11 missing values** belonged exclusively to customers with **`tenure == 0`** (newly joined customers who have not yet been billed; all 11 have `Churn = No`).
   - Imputed those 11 cells with **`0.0`**, which is semantically exact for zero tenure (and avoids dropping valid customer rows or distorting billing history with a dataset-wide median).
   - Added a guard raising a `ValueError` if any future data contains missing `TotalCharges` where `tenure != 0`.
4. **Duplicate Record Analysis:**
   - Exact duplicate rows (including `customerID`): **`0`**
   - Duplicate `customerID` values: **`0`** (`7,043` unique IDs)
   - Identical feature+target rows **after removing `customerID`**: **`22` extra rows** (across `42` total rows). Inspection confirmed every one of them is a distinct `tenure = 1`, `Month-to-month` customer on standard base phone/DSL/fiber plans with unique `customerID`s. They are **legitimate separate customers**, so all `7,043` rows were retained rather than blindly dropping valid early-tenure records.
5. **Categorical Consistency Verification:**
   - Confirmed no inconsistent casing, typos, or unexpected labels across all 15 categorical features.
   - Confirmed logical consistency:
     - `PhoneService == 'No'` matches `MultipleLines == 'No phone service'` (`682` rows) — **100% consistent**
     - `InternetService == 'No'` matches `'No internet service'` across all 6 internet add-on columns (`1,526` rows) — **100% consistent**
6. **Identifier Removal:** Dropped `customerID` because it is a unique arbitrary identifier with no predictive generalization value. No other features were removed.
7. **Binary Target Encoding:** Mapped `Churn` deterministically:
   - `No` → `0` (`5,174` rows)
   - `Yes` → `1` (`1,869` rows)

---

## 3. Feature Classification & `X` / `y` Separation

| Group | Count | Columns | Planned Pipeline Transform (Fit on `X_train` Only) |
| :--- | ---: | :--- | :--- |
| **Numerical (continuous)** | 3 | `tenure`, `MonthlyCharges`, `TotalCharges` | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| **Binary flag** | 1 | `SeniorCitizen` (`0`/`1`) | `SimpleImputer(strategy="most_frequent")` *(kept in `0`/`1` scale; not scaled)* |
| **Categorical (nominal/ordinal)** | 15 | `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| **Target (`y`)** | 1 | `Churn` (`0`/`1`) | Already binary integer (`int64`) |

> **Why keep `SimpleImputer` inside the preprocessing pipeline?** Although `dataset/cleaned_customer_churn.csv` has **0 missing values**, including `SimpleImputer` protects inference and future batches against unexpected nulls—and fitting it inside `Pipeline` ensures medians/modes come exclusively from `X_train`.

---

## 4. Planned Preprocessing Blueprint (Zero Leakage)

Implemented in [src/data/preprocessing.py](file:///d:/Customer-Churn-Prediction/src/data/preprocessing.py) via `build_preprocessor()`:

- Uses `sklearn.compose.ColumnTransformer` combining three sub-pipelines (`num`, `cat`, `bin`).
- **Strictly unfitted** in Step 4.
- In Step 5 (Modeling):
  1. Perform a **stratified** train-test split (`stratify=y`) first so both splits preserve the `26.54%` churn rate.
  2. Fit the preprocessor **only** on `X_train` (`fit_transform(X_train)`).
  3. Apply the fitted preprocessor to `X_test` using `.transform(X_test)` only.

*(One-hot encoding note: For linear models such as Logistic Regression, `TotalCharges` multicollinearity noted in EDA [`r = 0.826` with `tenure`] and dummy-variable correlation can be monitored during modeling via regularization or `drop="first"` experiments.)*

---

## 5. Class Imbalance Analysis & Strategy

| Class | Meaning | Count | Share (%) |
| :--- | :--- | ---: | ---: |
| `0` | Retained | 5,174 | 73.46% |
| `1` | Churned | 1,869 | 26.54% |

- **Imbalance ratio (`Neg : Pos`):** **`2.77 : 1`** (moderate imbalance — not extreme).

### Evaluation of Handling Options

| Strategy | Assessment | Recommendation |
| :--- | :--- | :--- |
| **No resampling + Probability / Threshold tuning** | Preserves true class priors and well-calibrated churn probabilities (important for retention ROI and risk scoring) | Good baseline |
| **Class Weighting** (`class_weight="balanced"` in Scikit-learn, `scale_pos_weight ≈ 2.77` in XGBoost) | Directly penalizes missed churners without fabricating synthetic customers or corrupting binary one-hot feature combinations | **Recommended first approach** during Step 5 |
| **SMOTE (inside CV / training fold only)** | Can help some boundary-sensitive models, but standard SMOTE generates fractional interpolations across one-hot encoded categorical flags unless `SMOTENC` is used | **Optional experiment only** inside `imblearn.pipeline.Pipeline` after train-test split |

> **No SMOTE applied here.** Any resampling must occur strictly inside the training fold *after* splitting to prevent data leakage and over-optimistic validation scores.

---

## 6. Post-Cleaning Validation Checklist

All assertions in `validate_cleaned_data()` passed on both the in-memory DataFrame and a round-trip `pd.read_csv("dataset/cleaned_customer_churn.csv")` reload:

- Exact shape: `(7043, 20)` (`19` features + `1` target)
- `customerID` removed
- Zero missing values (`df.isna().sum().sum() == 0`)
- `TotalCharges` dtype is `float64` (no negative values)
- `tenure` and `MonthlyCharges` non-negative
- `SeniorCitizen` contains strictly `{0, 1}`
- `Churn` dtype is `int64` and contains strictly `{0, 1}`
- Original CSV SHA-256 unchanged (`88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`)
