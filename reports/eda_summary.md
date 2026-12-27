# Exploratory Data Analysis (EDA) Summary Report

**Project:** Customer Churn Prediction & Retention Analytics  
**Step:** 3 — Exploratory Data Analysis  
**Source Dataset:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` *(read-only; SHA-256 unchanged)*  
**Notebook:** [notebooks/eda.ipynb](file:///d:/Customer-Churn-Prediction/notebooks/eda.ipynb)

> **Folder note:** To preserve the project's existing folder structure, the raw CSV resides in `data/raw/` (rather than `dataset/`). No data cleaning, feature engineering, column removal, or model training was performed in this step.

---

## 1. Dataset Overview

- **Rows:** `7,043` customers
- **Columns:** `21` attributes (`18` non-numeric/text columns including `TotalCharges`, `2` integer columns, `1` float column)
- **File size:** `977,501` bytes
- **SHA-256:** `88BE4B93FBE0CC83421AF1C503794C97C342ECA914C1576DB7C276E61D61358A`

### Numerical Summary (Raw + Temporary In-Memory `TotalCharges`)

| Feature | Count | Mean | Std Dev | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SeniorCitizen` (0/1) | 7,043 | 0.16 | 0.37 | 0 | 0 | 1 |
| `tenure` (months) | 7,043 | 32.37 | 24.56 | 0 | 29.00 | 72 |
| `MonthlyCharges` (\$) | 7,043 | 64.76 | 30.09 | 18.25 | 70.35 | 118.75 |
| `TotalCharges` (\$ — parsed in memory) | 7,032 | 2,283.30 | 2,266.77 | 18.80 | 1,397.48 | 8,684.80 |

---

## 2. Data Quality Assessment

| Check | Result | Notes |
| :--- | :--- | :--- |
| Standard missing values (`NaN`) | **0** across all 21 columns | Standard `isna().sum()` does not catch blank strings |
| Hidden blank / whitespace-only strings | **11** in `TotalCharges` (`' '`) | All 11 correspond to `tenure == 0` (brand-new customers not yet billed); causes `TotalCharges` to load as text (`str`) |
| Exact duplicate rows | **0** | Clean |
| Duplicate `customerID` values | **0** | All 7,043 IDs are unique |
| Leading/trailing whitespace (other columns) | **0** | Clean |
| Negative numeric values | **0** | Clean |
| Logical service consistency | **100% consistent** | `PhoneService == 'No'` matches `MultipleLines == 'No phone service'` (682 rows); `InternetService == 'No'` matches `'No internet service'` across all 6 internet add-on columns (1,526 rows) |
| Potential IQR outliers (`1.5 × IQR`) | **0** | `tenure`, `MonthlyCharges`, and parsed `TotalCharges` all stay within realistic bounds |

![Outlier Inspection Boxplots](figures/numeric_outliers.png)

> **Data preparation note for Step 4:** During future preprocessing, `TotalCharges` must be converted to numeric and its 11 blank values (all `tenure == 0`, all `Churn == 'No'`) handled explicitly (for example, imputing `0.0` or dropping, documented carefully). `customerID` should be excluded only during modeling because it is a unique identifier. No columns were removed here.

---

## 3. Customer Churn Overview

| Status | Customers | Share (%) |
| :--- | ---: | ---: |
| Retained (`No`) | 5,174 | 73.46% |
| Churned (`Yes`) | 1,869 | 26.54% |
| **Total** | **7,043** | **100.00%** |

![Customer Churn Distribution](figures/churn_distribution.png)

**In plain language:** Roughly **1 in 4 customers** left the company. Because nearly three-quarters stayed, the dataset is moderately imbalanced—when building ML models later, accuracy alone will be misleading, so metrics such as **Recall, Precision, F1-score, and ROC-AUC** should guide evaluation.

---

## 4. Feature Distributions

![Numerical Feature Distributions](figures/numeric_distributions.png)

- **Tenure** is U-shaped: many customers are either very new (`0–5` months) or long-term loyalists (`65–72` months).
- **Monthly Charges** peak sharply near **\$20/month** (basic/phone-only plans) with a broader second cluster around **\$70–\$105/month** (fiber optic and bundled plans).

![Categorical & Demographic Distributions](figures/categorical_distributions.png)

- **Contract Type:** Month-to-month (**55.02%**, 3,875), Two year (**24.07%**, 1,695), One year (**20.91%**, 1,473).
- **Payment Method:** Electronic check (**33.58%**, 2,365), Mailed check (**22.89%**, 1,612), Bank transfer automatic (**21.92%**, 1,544), Credit card automatic (**21.61%**, 1,522).
- **Internet Service:** Fiber optic (**43.96%**, 3,096), DSL (**34.37%**, 2,421), No internet (**21.67%**, 1,526).
- **Gender:** Balanced — Male (**50.48%**, 3,555) vs. Female (**49.52%**, 3,488).
- **Senior Citizens:** **16.21%** (1,142) vs. Non-Seniors **83.79%** (5,901).

---

## 5. Relationship Analysis — Key Churn Drivers

### Highest-Risk vs. Lowest-Risk Segments

| Segment | Total Customers | Churned | Churn Rate |
| :--- | ---: | ---: | ---: |
| `PaymentMethod = Electronic check` | 2,365 | 1,071 | **45.29%** |
| `Contract = Month-to-month` | 3,875 | 1,655 | **42.71%** |
| `InternetService = Fiber optic` | 3,096 | 1,297 | **41.89%** |
| `OnlineSecurity = No` | 3,498 | 1,461 | **41.77%** |
| `SeniorCitizen = 1 (Senior)` | 1,142 | 476 | **41.68%** |
| `TechSupport = No` | 3,473 | 1,446 | **41.64%** |
| `PaperlessBilling = Yes` | 4,171 | 1,400 | **33.57%** |
| --- | --- | --- | --- |
| `Contract = One year` | 1,473 | 166 | **11.27%** |
| `InternetService = No` | 1,526 | 113 | **7.40%** |
| `Contract = Two year` | 1,695 | 48 | **2.83%** |

![Churn Rate Across Key Service & Account Features](figures/churn_by_key_categories.png)

![Churn Rate Across Demographic & Household Features](figures/churn_by_demographics.png)

### Numerical Features: Churned vs. Retained

| Feature | Retained Mean (Median) | Churned Mean (Median) | Plain-Language Meaning |
| :--- | ---: | ---: | :--- |
| `tenure` | 37.57 mo (38.0) | 17.98 mo (10.0) | Half of all churned customers left within their first **10 months** |
| `MonthlyCharges` | \$61.27 (\$64.43) | \$74.44 (\$79.65) | Churned customers pay about **\$13/month more** on average |
| `TotalCharges` *(parsed)* | \$2,555.34 (\$1,683.60) | \$1,531.80 (\$703.55) | Lower lifetime spend reflects shorter tenure before leaving |

![Numerical Features vs Churn](figures/numeric_vs_churn.png)

### Correlation Heatmap (Numerical Features & Temporary Binary Churn)

![Correlation Heatmap](figures/correlation_heatmap.png)

| Feature Pair | Pearson `r` | Interpretation |
| :--- | ---: | :--- |
| `tenure` ↔ `TotalCharges` | **+0.826** | Very strong positive link (longer stay → higher cumulative bill) |
| `MonthlyCharges` ↔ `TotalCharges` | **+0.651** | Strong positive link (higher monthly bill → higher cumulative bill) |
| `tenure` ↔ `Churn` | **-0.354** | Moderate negative link (longer tenure → lower churn risk) |
| `TotalCharges` ↔ `Churn` | **-0.199** | Weak-to-moderate negative link (driven largely by tenure) |
| `MonthlyCharges` ↔ `Churn` | **+0.193** | Weak positive link (higher monthly bills → higher churn risk) |
| `SeniorCitizen` ↔ `Churn` | **+0.151** | Weak positive link (seniors churn somewhat more often) |

---

## 6. Key Findings in Simple Language

1. **Contracts matter most:** Month-to-month customers churn **15× more often** (`42.71%`) than two-year contract customers (`2.83%`).
2. **Early retention is critical:** Half of churned customers leave within their first **10 months**. Onboarding and early engagement offer the biggest retention upside.
3. **Fiber optic & billing friction stand out:** Fiber optic users (`41.89%`) and Electronic check payers (`45.29%`) show very high churn, suggesting potential pricing, service-experience, or payment-friction issues worth investigating.
4. **Support and security add-ons correlate with loyalty:** Customers without `OnlineSecurity` (`41.77%`) or `TechSupport` (`41.64%`) churn almost **3× more** than those who have them (`14.61%` and `15.17%`).
5. **Demographics:** **Gender has almost no effect** (`26.9%` Female vs. `26.2%` Male), while **Senior Citizens** (`41.7%`), customers without a **Partner** (`33.0%`), and customers without **Dependents** (`31.3%`) churn noticeably more.
6. **Watch multicollinearity in modeling:** `TotalCharges` is strongly correlated with `tenure` (`r = 0.83`) and `MonthlyCharges` (`r = 0.65`), which matters especially for linear models like Logistic Regression.

---

## 7. Generated Artifacts

- **Executed EDA Notebook:** `notebooks/eda.ipynb` (includes interactive Plotly charts)
- **Summary Report:** `reports/eda_summary.md`
- **Exported Figures (`reports/figures/`):**
  - `numeric_outliers.png`
  - `churn_distribution.png`
  - `numeric_distributions.png`
  - `categorical_distributions.png`
  - `churn_by_key_categories.png`
  - `churn_by_demographics.png`
  - `numeric_vs_churn.png`
  - `correlation_heatmap.png`

