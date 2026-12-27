# Customer Churn Prediction & Retention Analytics

An end-to-end machine learning project designed to predict customer churn and deliver actionable retention analytics through an interactive Streamlit dashboard.

## Project Status

**Phase:** Initial project setup complete. No datasets have been downloaded, and no models have been trained yet.

## Objectives

- **Predict Churn:** Identify customers at high risk of churning using supervised machine learning models (Scikit-learn, XGBoost).
- **Analyze Churn Drivers:** Uncover key behavioral, demographic, and service factors contributing to customer attrition.
- **Support Retention Decisions:** Present risk scores, KPIs, and retention insights via an interactive Streamlit web application.

## Tech Stack

| Category | Tools |
| :--- | :--- |
| Language | Python 3.12+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Persistence | Joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Notebooks | Jupyter |

## Project Structure

```text
Customer-Churn-Prediction/
├── app/                  # Streamlit web application
├── data/
│   ├── raw/              # Original, immutable datasets (git-ignored)
│   └── processed/        # Cleaned and transformed datasets (git-ignored)
├── models/               # Serialized trained models and artifacts (git-ignored)
├── notebooks/            # Jupyter notebooks for EDA and experimentation
├── reports/
│   └── figures/          # Exported charts and visual reports (git-ignored)
├── src/                  # Reusable Python source code package
│   ├── data/             # Data ingestion, validation, and preprocessing
│   ├── features/         # Feature engineering pipelines
│   ├── models/           # Model training, evaluation, and inference
│   └── utils/            # Shared utilities and configuration helpers
├── tests/                # Unit and integration tests
├── .gitignore            # Git ignore rules
├── requirements.txt      # Initial Python dependencies
└── README.md             # Project documentation
```

## Getting Started

### Prerequisites

- Python 3.12 or higher
- `pip`

### Environment Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the project dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Planned Workflow

1. Acquire and place raw customer data in `data/raw/`.
2. Perform exploratory data analysis (EDA) in `notebooks/`.
3. Build reproducible data preprocessing and feature engineering modules in `src/`.
4. Train, tune, and evaluate classification models (e.g., Logistic Regression, Random Forest, XGBoost).
5. Save the best pipeline and artifacts to `models/` using Joblib.
6. Build and launch the interactive retention analytics dashboard in `app/`.
7. Add automated tests in `tests/`.

