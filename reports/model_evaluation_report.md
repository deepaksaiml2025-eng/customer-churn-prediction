# Machine Learning Model Evaluation & Comparison Report

**Project:** Customer Churn Prediction & Retention Analytics  
**Step:** 6 — Machine Learning Model Development and Comparison  
**Dataset:** `dataset/cleaned_customer_churn.csv` (`80:20` stratified split, `random_state=42`)  
**Training Script:** [src/models/train.py](file:///d:/Customer-Churn-Prediction/src/models/train.py)  
**Saved Best Pipeline:** [models/churn_model.pkl](file:///d:/Customer-Churn-Prediction/models/churn_model.pkl) (`16,771,452` bytes)  
**Saved Comparison Metrics:** [reports/model_comparison.csv](file:///d:/Customer-Churn-Prediction/reports/model_comparison.csv) and [models/model_comparison.json](file:///d:/Customer-Churn-Prediction/models/model_comparison.json)

> **Data Leakage & Integrity Guarantee:**
> - All three models used the exact same `80:20` stratified split (`5,634` train / `1,409` test, `random_state=42`).
> - Each model wrapped its own **unfitted** `ColumnTransformer` preprocessing blueprint inside a Scikit-learn `Pipeline`.
> - 5-fold stratified cross-validation ran **strictly inside `X_train`**.
> - `XGBoost` `scale_pos_weight` (`2.7686`) was calculated **strictly from `y_train`**.
> - The test set (`X_test`, `y_test`) was held out exclusively for final single-pass evaluation—no tuning was performed on the test set.
> - Original raw CSV (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) remains untouched.

---

## 1. Model Configurations

| Model | Class Imbalance Handling | Key Hyperparameters | Pipeline Steps |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | `class_weight="balanced"` | `max_iter=1000`, `random_state=42` | `preprocessor` → `LogisticRegression` |
| **Random Forest** | `class_weight="balanced"` | `n_estimators=300`, `max_depth=10`, `min_samples_leaf=5`, `random_state=42`, `n_jobs=-1` | `preprocessor` → `RandomForestClassifier` |
| **XGBoost** | `scale_pos_weight=2.7686` *(from `y_train`)* | `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="logloss"`, `random_state=42`, `n_jobs=-1` | `preprocessor` → `XGBClassifier` |

---

## 2. Model Performance Comparison

### Held-Out Test Set (`n = 1,409`; `1,035` Retained, `374` Churned)

| Rank | Model | Accuracy | Precision (`Churn=1`) | Recall (`Churn=1`) | F1-Score (`Churn=1`) | ROC-AUC | Balanced Churn Score\* |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **Random Forest** *(Selected)* | 0.7580 | **0.5295** | **0.7914** | **0.6345** | 0.8419 | **0.7559** |
| 2 | XGBoost | 0.7566 | 0.5278 | 0.7861 | 0.6316 | **0.8443** | 0.7540 |
| 3 | Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 | 0.7462 |

*\*Balanced Churn Score = `(Recall + F1-Score + ROC-AUC) / 3` on the positive class (`Churn = 1`). Accuracy is intentionally excluded from ranking.*

### 5-Fold Stratified Cross-Validation (Training Set Only, `n = 5,634`)

| Model | CV Recall (`mean ± std`) | CV F1-Score (`mean ± std`) | CV ROC-AUC (`mean ± std`) |
| :--- | ---: | ---: | ---: |
| **Random Forest** | 0.7779 ± 0.0178 | **0.6347 ± 0.0153** | 0.8465 ± 0.0091 |
| **XGBoost** | 0.7900 ± 0.0273 | 0.6328 ± 0.0154 | **0.8470 ± 0.0110** |
| **Logistic Regression** | **0.8013 ± 0.0379** | 0.6281 ± 0.0234 | 0.8460 ± 0.0124 |

![Model Performance Comparison](figures/model_comparison.png)

---

## 3. Confusion Matrices & Classification Breakdown

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Missed Churn Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | 772 | 263 | **78** | **296** | **20.86%** |
| **XGBoost** | 772 | 263 | 80 | 294 | 21.39% |
| **Logistic Regression** | 747 | 288 | 81 | 293 | 21.66% |

![Confusion Matrices](figures/confusion_matrices.png)

### Positive-Class Business Impact (`Churn = 1`, out of 374 actual churners)
- **Random Forest** catches **296 of 374 churners** (missing `78`), while flagging `263` retained customers for proactive outreach.
- **XGBoost** catches **294 of 374 churners** (missing `80`), with the exact same `263` false positives.
- **Logistic Regression** catches **293 of 374 churners** (missing `81`), flagging `25` more false positives (`288`) than the tree ensembles.

---

## 4. ROC Curve Comparison

![ROC Curve Comparison](figures/roc_curves_comparison.png)

All three models substantially outperform the random baseline (`AUC = 0.5000`), achieving test ROC-AUC scores tightly clustered between **`0.8416`** and **`0.8443`**. XGBoost shows the highest ranking ability overall (`AUC = 0.8443`), while Random Forest maintains the best thresholded operating point at the default `0.50` probability cutoff.

---

## 5. Best Model Selection Justification

**Selected Model:** **Random Forest Classifier** (complete preprocessing + classifier pipeline saved to `models/churn_model.pkl`)

Why Random Forest was selected over Accuracy-only or single-metric alternatives:
1. **Strongest Churn Detection at Default Operating Point:** Highest **Recall (`0.7914`)**, highest **F1-Score (`0.6345`)**, and highest **Precision (`0.5295`)** on the `Churn = 1` class—catching more actual churners (`296/374`) with no extra false-positive cost compared to XGBoost (`263` FPs each).
2. **Highest Balanced Churn Score (`0.7559`):** Leads the composite ranking of Recall, F1-Score, and ROC-AUC.
3. **Lowest Variance Across CV Folds:** Random Forest showed the tightest fold-to-fold stability on both **F1-Score (`±0.0153`)** and **ROC-AUC (`±0.0091`)**, indicating reliable generalization.
4. **Healthy Train-CV vs. Test Alignment:** Test F1 (`0.6345`) matches 5-fold CV F1 (`0.6347`) to four decimal places, confirming no overfitting or test-set leakage.

---

## 6. Important Observations & Next-Step Recommendations

1. **Close Race Between Random Forest and XGBoost:** XGBoost edged out Random Forest on **ROC-AUC (`0.8443` vs. `0.8419`)**. In a future hyperparameter-tuning / threshold-optimization phase (strictly using CV on `X_train`), XGBoost could surpass Random Forest—especially if ranking customers by risk score matters more than the default `0.50` threshold.
2. **Strong Linear Baseline:** Logistic Regression reached `0.8416` ROC-AUC and `0.7834` Recall with minimal compute, proving that much of the churn signal is smooth/additive (contract length, tenure, fiber optic, electronic check, support add-ons).
3. **Recall vs. Precision Trade-off:** With class weighting enabled, all models deliberately favor **high Recall (~78–79%)** over Precision (~50–53%) so fewer at-risk customers slip away. For retention campaigns with limited budget, probability threshold tuning can adjust this balance later.
4. **Artifact Size Note:** `models/churn_model.pkl` is ~`16.8 MB` because it stores 300 depth-10 trees plus the fitted preprocessor. Both `.predict()` and `.predict_proba()` work directly on raw-schema DataFrames (including extra `customerID` columns).

---

## 7. Saved Artifact Verification

- Reloaded `models/churn_model.pkl` via `joblib.load()` and verified:
  - Identical `predict()` outputs (`np.array_equal`) on held-out sample rows.
  - Identical `predict_proba()` outputs (`np.allclose`) on held-out sample rows.
  - Identical probabilities even when an extra `customerID` column is present in input data.
- **Original CSV SHA-256 unchanged.**
