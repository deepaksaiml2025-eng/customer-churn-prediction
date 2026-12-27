"""Train, evaluate, compare, and persist churn classification pipelines.

Step 6: Machine Learning Model Development and Comparison.
- Reuses Step 5's stratified 80/20 split (random_state=42) and unfitted
  ColumnTransformer preprocessing blueprint inside each model's sklearn Pipeline.
- Handles class imbalance using class_weight='balanced' (Logistic Regression,
  Random Forest) and scale_pos_weight calculated from y_train ONLY (XGBoost).
- Saves the best balanced churn-detection pipeline to models/churn_model.pkl
  plus evaluation metrics and comparison charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.cleaning import PROJECT_ROOT
from src.preprocessing import (
    RANDOM_STATE,
    build_preprocessing_pipeline,
    load_cleaned_data,
    prepare_features_and_target,
    split_data,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "churn_model.pkl"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_JSON_PATH = MODELS_DIR / "model_comparison.json"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def build_model_pipelines(scale_pos_weight: float) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Construct unfitted preprocessing + classifier pipelines and metadata."""
    configs: dict[str, dict[str, Any]] = {
        "Logistic Regression": {
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
        "Random Forest": {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
        "XGBoost": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": round(scale_pos_weight, 4),
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    }

    estimators = {
        "Logistic Regression": LogisticRegression(**configs["Logistic Regression"]),
        "Random Forest": RandomForestClassifier(**configs["Random Forest"]),
        "XGBoost": XGBClassifier(**configs["XGBoost"]),
    }

    pipelines: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
    for name, estimator in estimators.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("classifier", estimator),
            ]
        )
        pipelines[name] = (pipe, configs[name])
    return pipelines


def evaluate_on_test(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline strictly on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "classification_report_text": classification_report(
            y_test, y_pred, target_names=["Retained (0)", "Churned (1)"], digits=4
        ),
        "classification_report_dict": classification_report(
            y_test, y_pred, target_names=["Retained (0)", "Churned (1)"], output_dict=True
        ),
        "y_proba": y_proba,
        "y_pred": y_pred,
    }
    # Balanced churn-detection score (does NOT use accuracy).
    metrics["balanced_churn_score"] = float(
        (metrics["recall"] + metrics["f1_score"] + metrics["roc_auc"]) / 3.0
    )
    return metrics


def plot_confusion_matrices(
    results: list[dict[str, Any]],
    out_path: Path = FIGURES_DIR / "confusion_matrices.png",
) -> None:
    """Save side-by-side annotated confusion matrices for all models."""
    fig, axes = plt.subplots(1, len(results), figsize=(16, 4.8))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        row_pcts = cm / cm.sum(axis=1, keepdims=True) * 100
        labels = np.array(
            [
                [f"{cm[i, j]:,}\n({row_pcts[i, j]:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        sns.heatmap(
            cm,
            annot=labels,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=0.8,
            xticklabels=["Pred: No (0)", "Pred: Yes (1)"],
            yticklabels=["Actual: No (0)", "Actual: Yes (1)"],
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{res['model']}\nRecall: {res['recall']:.3f} | F1: {res['f1_score']:.3f}"
        )

    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (n = 1,409)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    results: list[dict[str, Any]],
    y_test: pd.Series,
    out_path: Path = FIGURES_DIR / "roc_curves_comparison.png",
) -> None:
    """Save overlaid ROC curves comparing all three models."""
    colors = ["#457B9D", "#2A9D8F", "#E76F51"]
    fig, ax = plt.subplots(figsize=(8, 6))

    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.3,
            label=f"{res['model']} (AUC = {res['roc_auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#6C757D", linewidth=1.3, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("ROC Curve Comparison — Customer Churn Prediction (Test Set)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Churn Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "model_comparison.png",
) -> None:
    """Save grouped bar chart comparing key metrics across all three models."""
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    label_map = {
        "accuracy": "Accuracy",
        "precision": "Precision (Churn=1)",
        "recall": "Recall (Churn=1)",
        "f1_score": "F1-Score (Churn=1)",
        "roc_auc": "ROC-AUC",
    }
    melted = comparison_df[["model"] + metric_cols].melt(
        id_vars="model", var_name="metric", value_name="score"
    )
    melted["metric"] = melted["metric"].map(label_map)

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    sns.barplot(
        data=melted,
        x="metric",
        y="score",
        hue="model",
        palette=["#457B9D", "#2A9D8F", "#E76F51"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3, rotation=0)

    ax.set_title("Model Performance Comparison on Held-Out Test Set (n = 1,409)")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Model", loc="upper left", ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cleaned_data()
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Calculate XGBoost scale_pos_weight strictly from training target only.
    neg_train = int((y_train == 0).sum())
    pos_train = int((y_train == 1).sum())
    scale_pos_weight = neg_train / pos_train

    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"Train class counts: 0={neg_train}, 1={pos_train} | scale_pos_weight={scale_pos_weight:.4f}")

    pipelines = build_model_pipelines(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    fitted_pipelines: dict[str, Pipeline] = {}
    results: list[dict[str, Any]] = []
    cv_summaries: dict[str, dict[str, float]] = {}
    configs: dict[str, dict[str, Any]] = {}

    for name, (pipe, cfg) in pipelines.items():
        print(f"\n--- Training & Evaluating: {name} ---")
        configs[name] = cfg

        # 5-fold stratified CV strictly inside training data (no test leakage).
        cv_out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=-1)
        cv_summaries[name] = {
            "cv_accuracy_mean": round(float(cv_out["test_accuracy"].mean()), 4),
            "cv_precision_mean": round(float(cv_out["test_precision"].mean()), 4),
            "cv_recall_mean": round(float(cv_out["test_recall"].mean()), 4),
            "cv_recall_std": round(float(cv_out["test_recall"].std()), 4),
            "cv_f1_mean": round(float(cv_out["test_f1"].mean()), 4),
            "cv_f1_std": round(float(cv_out["test_f1"].std()), 4),
            "cv_roc_auc_mean": round(float(cv_out["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_out["test_roc_auc"].std()), 4),
        }

        # Fit pipeline on full training set ONLY and evaluate once on X_test.
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        res = evaluate_on_test(name, pipe, X_test, y_test)
        results.append(res)

        print(f"5-fold CV (Train) -> Recall: {cv_summaries[name]['cv_recall_mean']:.4f} ± {cv_summaries[name]['cv_recall_std']:.4f} | "
              f"F1: {cv_summaries[name]['cv_f1_mean']:.4f} ± {cv_summaries[name]['cv_f1_std']:.4f} | "
              f"ROC-AUC: {cv_summaries[name]['cv_roc_auc_mean']:.4f} ± {cv_summaries[name]['cv_roc_auc_std']:.4f}")
        print(f"Test Set          -> Accuracy: {res['accuracy']:.4f} | Precision: {res['precision']:.4f} | "
              f"Recall: {res['recall']:.4f} | F1: {res['f1_score']:.4f} | ROC-AUC: {res['roc_auc']:.4f} | "
              f"Balanced Score: {res['balanced_churn_score']:.4f}")
        print("Confusion Matrix [[TN, FP], [FN, TP]]:", res["confusion_matrix"])
        print(res["classification_report_text"])

    # Build comparison table sorted by balanced churn-detection score (NOT accuracy).
    rows = []
    for res in results:
        name = res["model"]
        cv_s = cv_summaries[name]
        rows.append({
            "model": name,
            "accuracy": round(res["accuracy"], 4),
            "precision": round(res["precision"], 4),
            "recall": round(res["recall"], 4),
            "f1_score": round(res["f1_score"], 4),
            "roc_auc": round(res["roc_auc"], 4),
            "balanced_churn_score": round(res["balanced_churn_score"], 4),
            "cv_recall_mean": cv_s["cv_recall_mean"],
            "cv_f1_mean": cv_s["cv_f1_mean"],
            "cv_roc_auc_mean": cv_s["cv_roc_auc_mean"],
            "tn": res["tn"],
            "fp": res["fp"],
            "fn": res["fn"],
            "tp": res["tp"],
        })

    comparison_df = pd.DataFrame(rows).sort_values(
        by="balanced_churn_score", ascending=False
    ).reset_index(drop=True)
    comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)

    best_model_name = str(comparison_df.loc[0, "model"])
    best_pipeline = fitted_pipelines[best_model_name]

    # Save complete preprocessing + best model pipeline using Joblib.
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    # Round-trip verification of saved pipeline (including raw-like ID column handling).
    loaded_pipeline = joblib.load(BEST_MODEL_PATH)
    sample_X = X_test.iloc[:10].copy()
    preds_mem = best_pipeline.predict(sample_X)
    proba_mem = best_pipeline.predict_proba(sample_X)
    preds_disk = loaded_pipeline.predict(sample_X)
    proba_disk = loaded_pipeline.predict_proba(sample_X)
    assert np.array_equal(preds_mem, preds_disk), "Loaded model predictions mismatch!"
    assert np.allclose(proba_mem, proba_disk), "Loaded model probabilities mismatch!"

    # Also test robustness if caller passes customerID column.
    sample_with_id = sample_X.copy()
    sample_with_id["customerID"] = [f"TEST-{i:04d}" for i in range(len(sample_with_id))]
    proba_with_id = loaded_pipeline.predict_proba(sample_with_id)
    assert np.allclose(proba_disk, proba_with_id), "Extra ID column altered predictions!"

    # Save structured JSON artifact.
    json_payload = {
        "selected_model": best_model_name,
        "selection_criterion": "mean(Recall, F1-Score, ROC-AUC) on held-out test set (positive class Churn=1; accuracy excluded from ranking)",
        "random_state": RANDOM_STATE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "scale_pos_weight_from_train": round(scale_pos_weight, 4),
        "saved_model_path": str(BEST_MODEL_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "model_configs": configs,
        "cv_summaries_train_5fold": cv_summaries,
        "comparison_table": rows,
        "detailed_reports": {
            res["model"]: {
                "confusion_matrix": res["confusion_matrix"],
                "classification_report": res["classification_report_dict"],
            }
            for res in results
        },
        "round_trip_verified": True,
    }
    COMPARISON_JSON_PATH.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Save visual evaluation charts.
    plot_confusion_matrices(results)
    plot_roc_curves(results, y_test)
    plot_model_comparison(comparison_df)

    print("\n=== MODEL COMPARISON SUMMARY (SORTED BY BALANCED CHURN SCORE) ===")
    print(comparison_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc", "balanced_churn_score"]].to_string(index=False))
    print(f"\nSelected best model: {best_model_name}")
    print(f"Saved pipeline     : {BEST_MODEL_PATH} ({BEST_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"Saved metrics CSV  : {COMPARISON_CSV_PATH}")
    print(f"Saved metrics JSON : {COMPARISON_JSON_PATH}")
    print("Round-trip Joblib reload & predict_proba verification: PASSED (including extra customerID column check).")


if __name__ == "__main__":
    main()
