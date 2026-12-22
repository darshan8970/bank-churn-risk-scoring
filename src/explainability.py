"""Model explainability: Feature Importance, Exact TreeSHAP, and Partial Dependence Plots."""

from __future__ import annotations

import importlib.util
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.model_selection import train_test_split

from src.config import (
    BEST_MODEL_PATH,
    EXPLAINABILITY_SUMMARY_PATH,
    FEATURE_IMPORTANCE_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SHAP_CACHE_PATH,
    TEST_SIZE,
)
from src.preprocessing import (
    get_transformed_feature_names,
    load_raw_data,
    prepare_features_and_target,
)


def _compute_shap_matrix(pipeline, X_transformed: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, float, str]:
    """Compute exact Shapley additive contributions (TreeSHAP).

    Uses `shap.TreeExplainer` if `shap` is installed, otherwise LightGBM's native
    C++ exact TreeSHAP (`pred_contrib=True`), or falls back to a linear-model
    contribution formula for Logistic Regression.
    """
    model = pipeline.named_steps["model"]

    if importlib.util.find_spec("shap") is not None:
        import shap

        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_transformed)
        if isinstance(vals, list):
            vals = vals[1]
        base = explainer.expected_value
        base_val = float(base[1]) if isinstance(base, (list, np.ndarray)) else float(base)
        return np.asarray(vals, dtype=np.float32), base_val, "shap.TreeExplainer"

    if hasattr(model, "predict") and model.__class__.__name__ == "LGBMClassifier":
        contrib = model.predict(X_transformed, pred_contrib=True)
        contrib = np.asarray(contrib, dtype=np.float32)
        shap_vals = contrib[:, :-1]
        base_val = float(np.mean(contrib[:, -1]))
        return shap_vals, base_val, "LightGBM native TreeSHAP (pred_contrib=True)"

    # Fallback: try LightGBM model artifact if best model is non-LGBM
    lgbm_path = BEST_MODEL_PATH.parent / "lightgbm.joblib"
    if lgbm_path.exists():
        lgbm_pipe = joblib.load(lgbm_path)
        contrib = np.asarray(
            lgbm_pipe.named_steps["model"].predict(X_transformed, pred_contrib=True),
            dtype=np.float32,
        )
        return (
            contrib[:, :-1],
            float(np.mean(contrib[:, -1])),
            "Surrogate LightGBM exact TreeSHAP (pred_contrib=True)",
        )

    if hasattr(model, "coef_"):
        coefs = model.coef_.ravel()
        means = np.mean(X_transformed, axis=0)
        shap_vals = (X_transformed - means) * coefs
        base_val = float(model.intercept_[0] + np.dot(means, coefs))
        return np.asarray(shap_vals, dtype=np.float32), base_val, "Linear log-odds contribution"

    return np.zeros_like(X_transformed, dtype=np.float32), 0.0, "unavailable"


def _plot_shap_bar(importance_df: pd.DataFrame, out_path):
    top = importance_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    bars = ax.barh(top["feature"], top["mean_abs_shap"], color="#1f4e79", edgecolor="white")
    ax.set_title("Global Feature Importance (Mean |SHAP| Impact on Log-Odds)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, top["mean_abs_shap"]):
        ax.text(val + top["mean_abs_shap"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_beeswarm(shap_vals: np.ndarray, X_transformed: np.ndarray, feature_names: list[str], out_path, top_n: int = 12):
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n][::-1]

    rng = np.random.default_rng(RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(10.2, 6.6))
    cmap = plt.get_cmap("coolwarm")

    for row_i, feat_i in enumerate(top_idx):
        vals = shap_vals[:, feat_i]
        feat_vals = X_transformed[:, feat_i]
        vmin, vmax = np.percentile(feat_vals, 2), np.percentile(feat_vals, 98)
        norm_vals = np.clip((feat_vals - vmin) / (vmax - vmin + 1e-9), 0, 1)
        jitter = rng.normal(0, 0.13, size=len(vals))
        ax.scatter(vals, row_i + jitter, c=norm_vals, cmap=cmap, s=11, alpha=0.65, edgecolors="none")

    ax.axvline(0, color="#2c3e50", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(range(len(top_idx)), labels=[feature_names[i] for i in top_idx])
    ax.set_xlabel("SHAP Value (Impact on Churn Log-Odds:  ← Retain  |  Churn →)")
    ax.set_title("SHAP Summary Beeswarm Plot (Top 12 Churn Drivers)", fontsize=12.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.72, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low value", "High value"])
    cbar.set_label("Feature value")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_pdp(pipeline, X_test: pd.DataFrame, out_path):
    pdp_features = ["Age", "NumOfProducts", "IsActiveMember", "Balance"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.suptitle("Partial Dependence Plots (Marginal Effect on Churn Probability)", fontsize=13, fontweight="bold", y=0.98)

    PartialDependenceDisplay.from_estimator(
        pipeline,
        X_test,
        features=pdp_features,
        grid_resolution=30,
        kind="average",
        ax=axes.ravel(),
        line_kw={"color": "#1f4e79", "linewidth": 2.3},
    )
    for ax in axes.ravel():
        ax.grid(alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel("Predicted Churn Probability")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _compute_pdp_curves(pipeline, X_test: pd.DataFrame) -> dict:
    """Compute numeric PDP curves for interactive frontend plotting."""
    curves = {}
    grid_features = {
        "Age": np.linspace(18, 80, 32),
        "CreditScore": np.linspace(350, 850, 30),
        "Balance": np.linspace(0, 220000, 30),
        "NumOfProducts": np.array([1, 2, 3, 4], dtype=float),
        "IsActiveMember": np.array([0, 1], dtype=float),
        "Tenure": np.arange(0, 11, dtype=float),
    }
    sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE).copy()
    for feat, grid in grid_features.items():
        probs = []
        for val in grid:
            tmp = sample.copy()
            tmp[feat] = val
            probs.append(float(np.mean(pipeline.predict_proba(tmp)[:, 1])))
        curves[feat] = {
            "values": [round(float(v), 2) for v in grid],
            "mean_churn_probability": [round(p, 4) for p in probs],
        }
    return curves


def run_explainability(data_path=RAW_DATA_PATH) -> dict:
    """Generate global feature importance, exact TreeSHAP values/plots, and PDP artifacts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(BEST_MODEL_PATH)
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df = load_raw_data(data_path)
    X, y = prepare_features_and_target(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    X_eng = pipeline.named_steps["feature_engineer"].transform(X_test)
    X_trans = pipeline.named_steps["preprocessor"].transform(X_eng)
    feature_names = get_transformed_feature_names(pipeline)

    # 1. Exact TreeSHAP values
    shap_vals, base_value, shap_method = _compute_shap_matrix(pipeline, X_trans, feature_names)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

    # 2. Permutation importance on raw hold-out test features (ROC-AUC drop)
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "raw_feature": X_test.columns,
                "perm_auc_importance_mean": np.round(perm.importances_mean, 5),
                "perm_auc_importance_std": np.round(perm.importances_std, 5),
            }
        )
        .sort_values("perm_auc_importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Native model feature importances (if tree model)
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
        model_imp = raw_imp / (raw_imp.sum() if raw_imp.sum() > 0 else 1.0)
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(model.coef_.ravel())
        model_imp = raw_imp / (raw_imp.sum() if raw_imp.sum() > 0 else 1.0)
    else:
        model_imp = np.zeros(len(feature_names))

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.round(mean_abs_shap, 5),
                "normalized_model_importance": np.round(model_imp, 5),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    # Save cached SHAP arrays for fast UI inspection
    np.savez_compressed(
        SHAP_CACHE_PATH,
        shap_values=shap_vals,
        X_transformed=X_trans.astype(np.float32),
        feature_names=np.array(feature_names, dtype=object),
        base_value=np.array([base_value], dtype=np.float32),
    )

    # Figures
    _plot_shap_bar(importance_df, FIGURES_DIR / "shap_feature_importance.png")
    _plot_shap_beeswarm(shap_vals, X_trans, feature_names, FIGURES_DIR / "shap_beeswarm.png")
    _plot_pdp(pipeline, X_test, FIGURES_DIR / "partial_dependence_plots.png")

    # Numeric PDP curves for future Streamlit dashboard
    pdp_curves = _compute_pdp_curves(pipeline, X_test)

    summary = {
        "best_model_name": metadata["best_model_name"],
        "shap_method": shap_method,
        "shap_base_value_log_odds": round(float(base_value), 5),
        "top_10_shap_features": importance_df.head(10).to_dict(orient="records"),
        "permutation_importance_raw": perm_df.to_dict(orient="records"),
        "pdp_curves": pdp_curves,
    }
    with open(EXPLAINABILITY_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Explainability complete via {shap_method}. Top 5 SHAP features:")
    for row in importance_df.head(5).itertuples(index=False):
        print(f"  - {row.feature}: mean|SHAP|={row.mean_abs_shap:.4f}")
    return summary


if __name__ == "__main__":
    run_explainability()
