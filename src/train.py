"""Model training, cross-validation, evaluation, threshold analysis, and artifact saving."""

from __future__ import annotations

import importlib.util
import json
from typing import Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    CV_FOLDS,
    CV_RESULTS_PATH,
    FIGURES_DIR,
    METRICS_CSV_PATH,
    METRICS_JSON_PATH,
    MODELS_DIR,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_PREDICTIONS_PATH,
    TEST_SIZE,
    THRESHOLD_CSV_PATH,
)
from src.preprocessing import (
    build_full_preprocessing_pipeline,
    get_transformed_feature_names,
    load_raw_data,
    prepare_features_and_target,
)


def build_candidate_models() -> Dict[str, tuple[object, bool]]:
    """Return dict of model_name -> (estimator, scale_numeric)."""
    models: Dict[str, tuple[object, bool]] = {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=8,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.85,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=250,
                learning_rate=0.04,
                num_leaves=31,
                subsample_for_bin=50000,
                colsample_bytree=0.85,
                subsample=0.85,
                min_child_samples=25,
                random_state=RANDOM_STATE,
                verbose=-1,
                n_jobs=-1,
            ),
            False,
        ),
    }

    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=4,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        )

    return models


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute classification & probability calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
    }


def analyze_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Sweep probability thresholds to balance precision, recall, F1, and false alarms."""
    thresholds = np.round(np.arange(0.10, 0.91, 0.02), 2)
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, y_prob, threshold=float(t))
        rows.append(
            {
                "threshold": m["threshold"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "false_positive_rate": m["false_positive_rate"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }
        )
    df = pd.DataFrame(rows)
    # Optimal F1 threshold
    best_idx = df["f1_score"].idxmax()
    best_threshold = float(df.loc[best_idx, "threshold"])
    return df, best_threshold


def _save_evaluation_figures(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    best_name: str,
    best_threshold: float,
    threshold_df: pd.DataFrame,
):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    colors = ["#7f8c8d", "#8e44ad", "#2980b9", "#27ae60", "#c0392b", "#d35400"]

    # ROC & Precision-Recall curves side by side
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle("Model Discrimination Curves (Stratified Hold-Out Test Set)", fontsize=13, fontweight="bold")

    for i, (name, probs) in enumerate(model_probs.items()):
        color = colors[i % len(colors)]
        lw = 2.4 if name == best_name else 1.5
        alpha = 1.0 if name == best_name else 0.78

        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=color, linewidth=lw, alpha=alpha)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap_val:.3f})", color=color, linewidth=lw, alpha=alpha)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#bdc3c7", linewidth=1)
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.3)

    baseline_pos = float(y_test.mean())
    axes[1].axhline(baseline_pos, linestyle="--", color="#bdc3c7", linewidth=1, label=f"Baseline ({baseline_pos:.2f})")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIGURES_DIR / "model_roc_pr_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Threshold analysis & confusion matrix for best model
    best_probs = model_probs[best_name]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.suptitle(f"Best Model Threshold Optimization & Confusion Matrix ({best_name})", fontsize=13, fontweight="bold")

    axes[0].plot(threshold_df["threshold"], threshold_df["precision"], label="Precision", color="#2980b9", lw=2)
    axes[0].plot(threshold_df["threshold"], threshold_df["recall"], label="Recall", color="#c0392b", lw=2)
    axes[0].plot(threshold_df["threshold"], threshold_df["f1_score"], label="F1-Score", color="#27ae60", lw=2.2)
    axes[0].axvline(best_threshold, linestyle="--", color="#2c3e50", lw=1.4, label=f"Optimal F1 t={best_threshold:.2f}")
    axes[0].axvline(0.50, linestyle=":", color="#7f8c8d", lw=1.2, label="Default t=0.50")
    axes[0].set_title("Precision / Recall / F1 vs Decision Threshold")
    axes[0].set_xlabel("Probability Threshold")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    y_pred_opt = (best_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_opt)
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1], labels=["Retained (0)", "Churned (1)"])
    axes[1].set_yticks([0, 1], labels=["Retained (0)", "Churned (1)"])
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")
    axes[1].set_title(f"Confusion Matrix (t={best_threshold:.2f})")
    for (r, c), val in np.ndenumerate(cm):
        color = "white" if val > cm.max() / 2 else "#1a252f"
        axes[1].text(c, r, f"{val}\n({val / cm.sum():.1%})", ha="center", va="center", color=color, fontweight="bold", fontsize=10)
    plt.colorbar(im, ax=axes[1], shrink=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIGURES_DIR / "best_model_threshold_cm.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(data_path=RAW_DATA_PATH) -> dict:
    """Train all candidate models with stratified CV and evaluate on hold-out test set."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(data_path)
    X, y = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_models()

    metrics_rows = []
    cv_summary = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    model_probs: dict[str, np.ndarray] = {}

    for name, (estimator, scale_numeric) in candidates.items():
        pipe = Pipeline(
            steps=[
                ("feature_engineer", build_full_preprocessing_pipeline(scale_numeric=scale_numeric).named_steps["feature_engineer"]),
                ("preprocessor", build_full_preprocessing_pipeline(scale_numeric=scale_numeric).named_steps["preprocessor"]),
                ("model", estimator),
            ]
        )

        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1", "precision", "recall", "accuracy"],
            n_jobs=-1,
        )
        cv_summary[name] = {
            metric: {
                "mean": round(float(np.mean(cv_scores[f"test_{metric}"])), 4),
                "std": round(float(np.std(cv_scores[f"test_{metric}"])), 4),
            }
            for metric in ["roc_auc", "f1", "precision", "recall", "accuracy"]
        }

        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test.to_numpy(), probs, threshold=0.50)

        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS_DIR / f"{slug}.joblib")

        fitted_pipelines[name] = pipe
        model_probs[name] = probs

        row = {
            "model": name,
            "cv_roc_auc_mean": cv_summary[name]["roc_auc"]["mean"],
            "cv_roc_auc_std": cv_summary[name]["roc_auc"]["std"],
            "cv_f1_mean": cv_summary[name]["f1"]["mean"],
            **test_metrics,
        }
        metrics_rows.append(row)
        print(
            f"[{name:20s}] CV ROC-AUC={row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f} | "
            f"Test ROC-AUC={row['roc_auc']:.4f} | F1={row['f1_score']:.4f} | P={row['precision']:.4f} | R={row['recall']:.4f}"
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by=["roc_auc", "cv_roc_auc_mean"], ascending=False).reset_index(drop=True)
    best_name = str(metrics_df.iloc[0]["model"])
    best_pipe = fitted_pipelines[best_name]
    best_probs = model_probs[best_name]

    threshold_df, best_threshold = analyze_thresholds(y_test.to_numpy(), best_probs)
    best_metrics_default = compute_metrics(y_test.to_numpy(), best_probs, threshold=0.50)
    best_metrics_tuned = compute_metrics(y_test.to_numpy(), best_probs, threshold=best_threshold)

    # Save artifacts
    joblib.dump(best_pipe, BEST_MODEL_PATH)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)
    threshold_df.to_csv(THRESHOLD_CSV_PATH, index=False)

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_df.to_dict(orient="records"), f, indent=2)
    with open(CV_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)

    # Save test predictions (with key original features for cohort charts & auditing)
    pred_df = X_test.copy()
    pred_df["ActualExited"] = y_test.to_numpy()
    pred_df["ChurnProbability"] = np.round(best_probs, 6)
    pred_df["PredictedExitedDefault"] = (best_probs >= 0.50).astype(int)
    pred_df["PredictedExitedTuned"] = (best_probs >= best_threshold).astype(int)
    pred_df["RiskTier"] = pd.cut(
        pred_df["ChurnProbability"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    pred_df.to_csv(TEST_PREDICTIONS_PATH, index=False)

    feature_names = get_transformed_feature_names(best_pipe)
    metadata = {
        "best_model_name": best_name,
        "best_model_file": BEST_MODEL_PATH.name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "default_threshold": 0.50,
        "optimal_f1_threshold": best_threshold,
        "best_model_metrics_default": best_metrics_default,
        "best_model_metrics_tuned": best_metrics_tuned,
        "transformed_feature_names": feature_names,
        "candidate_models": list(candidates.keys()),
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    _save_evaluation_figures(
        y_test=y_test.to_numpy(),
        model_probs=model_probs,
        best_name=best_name,
        best_threshold=best_threshold,
        threshold_df=threshold_df,
    )

    print(
        f"\nBest model: {best_name} | Test ROC-AUC={best_metrics_default['roc_auc']:.4f} | "
        f"Default t=0.50 F1={best_metrics_default['f1_score']:.4f} | "
        f"Tuned t={best_threshold:.2f} F1={best_metrics_tuned['f1_score']:.4f} "
        f"(Precision={best_metrics_tuned['precision']:.4f}, Recall={best_metrics_tuned['recall']:.4f})"
    )
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
