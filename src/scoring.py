"""UI-agnostic backend scoring & analytics engine for the Bank Customer Churn system.

This module exposes clean Python functions designed to be called directly by
a future Streamlit frontend (or FastAPI / notebook / batch job):
- score_customer(...)
- explain_customer(...)
- simulate_what_if(...)
- get_probability_distribution(...)
- get_feature_importance(...)
- get_model_summary(...)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    EXPLAINABILITY_SUMMARY_PATH,
    FEATURE_IMPORTANCE_PATH,
    METRICS_JSON_PATH,
    MODEL_METADATA_PATH,
    RAW_INPUT_FEATURES,
    RISK_TIERS,
    SHAP_CACHE_PATH,
    TEST_PREDICTIONS_PATH,
    THRESHOLD_CSV_PATH,
    VALID_GENDERS,
    VALID_GEOGRAPHIES,
)
import src.preprocessing  # noqa: F401  (required when unpickling custom transformer)
from src.preprocessing import get_transformed_feature_names


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[Any, dict]:
    """Load and cache the trained best-model pipeline and metadata.

    Falls back to retraining from the bundled CSV if a cross-version
    pickle incompatibility (ModuleNotFoundError) ever occurs on cloud hosting.
    """
    try:
        pipeline = joblib.load(BEST_MODEL_PATH)
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return pipeline, metadata
    except ModuleNotFoundError:
        from src.train import train_and_evaluate

        train_and_evaluate()
        pipeline = joblib.load(BEST_MODEL_PATH)
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return pipeline, metadata


def _classify_risk_tier(probability: float) -> str:
    for tier, (low, high) in RISK_TIERS.items():
        if low <= probability < high:
            return tier
    return "High"


def _recommended_action(probability: float, profile: dict) -> str:
    if probability >= 0.60:
        if profile.get("IsActiveMember", 1) == 0:
            return "Immediate proactive outreach: re-engagement offer, dedicated advisor check-in, and fee waiver review."
        if profile.get("NumOfProducts", 1) >= 3:
            return "High-priority product friction review: simplify bundled products and assign relationship manager."
        return "Immediate retention intervention: personalized loyalty offer and balance-retention incentive."
    if probability >= 0.30:
        if profile.get("IsActiveMember", 1) == 0:
            return "Targeted digital activation nudge: mobile banking benefits and personalized product recommendation."
        return "Monitor and nurture: schedule quarterly check-in and cross-sell complementary low-friction product."
    return "Standard relationship management: maintain service quality and consider long-term loyalty rewards."


def validate_customer_input(customer: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a single customer feature dictionary."""
    missing = [col for col in RAW_INPUT_FEATURES if col not in customer]
    if missing:
        raise ValueError(f"Missing required customer features: {missing}")

    geo = str(customer["Geography"])
    if geo not in VALID_GEOGRAPHIES:
        raise ValueError(f"Geography must be one of {VALID_GEOGRAPHIES}, got {geo!r}")

    gender = str(customer["Gender"])
    if gender not in VALID_GENDERS:
        raise ValueError(f"Gender must be one of {VALID_GENDERS}, got {gender!r}")

    cleaned = {
        "CreditScore": float(customer["CreditScore"]),
        "Geography": geo,
        "Gender": gender,
        "Age": float(customer["Age"]),
        "Tenure": float(customer["Tenure"]),
        "Balance": float(customer["Balance"]),
        "NumOfProducts": int(customer["NumOfProducts"]),
        "HasCrCard": int(bool(customer["HasCrCard"])),
        "IsActiveMember": int(bool(customer["IsActiveMember"])),
        "EstimatedSalary": float(customer["EstimatedSalary"]),
    }
    return cleaned


def _customer_to_df(customer: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([validate_customer_input(customer)])


def explain_customer(customer: Dict[str, Any], top_k: int = 8) -> Dict[str, Any]:
    """Compute local TreeSHAP contributions for a single customer profile."""
    pipeline, _ = load_model_bundle()
    df_row = _customer_to_df(customer)
    X_eng = pipeline.named_steps["feature_engineer"].transform(df_row)
    X_trans = pipeline.named_steps["preprocessor"].transform(X_eng)
    feature_names = get_transformed_feature_names(pipeline)
    model = pipeline.named_steps["model"]

    if model.__class__.__name__ == "LGBMClassifier":
        contrib = np.asarray(model.predict(X_trans, pred_contrib=True), dtype=float)[0]
        shap_vals = contrib[:-1]
        base_value = float(contrib[-1])
        method = "LightGBM native TreeSHAP"
    elif (BEST_MODEL_PATH.parent / "lightgbm.joblib").exists():
        try:
            lgbm_pipe = joblib.load(BEST_MODEL_PATH.parent / "lightgbm.joblib")
        except ModuleNotFoundError:
            from src.train import train_and_evaluate

            train_and_evaluate()
            lgbm_pipe = joblib.load(BEST_MODEL_PATH.parent / "lightgbm.joblib")
        lgbm_eng = lgbm_pipe.named_steps["feature_engineer"].transform(df_row)
        lgbm_trans = lgbm_pipe.named_steps["preprocessor"].transform(lgbm_eng)
        contrib = np.asarray(lgbm_pipe.named_steps["model"].predict(lgbm_trans, pred_contrib=True), dtype=float)[0]
        shap_vals = contrib[:-1]
        base_value = float(contrib[-1])
        method = "Surrogate LightGBM exact TreeSHAP"
    elif hasattr(model, "coef_"):
        cache = np.load(SHAP_CACHE_PATH, allow_pickle=True)
        means = cache["X_transformed"].mean(axis=0)
        coefs = model.coef_.ravel()
        shap_vals = (X_trans[0] - means) * coefs
        base_value = float(model.intercept_[0] + np.dot(means, coefs))
        method = "Linear log-odds contribution"
    else:
        return {"method": "unavailable", "base_value_log_odds": 0.0, "drivers": []}

    drivers = [
        {
            "feature": fname,
            "shap_value": round(float(sval), 5),
            "direction": "increases_risk" if sval > 0 else "decreases_risk",
        }
        for fname, sval in zip(feature_names, shap_vals)
    ]
    drivers.sort(key=lambda d: abs(d["shap_value"]), reverse=True)

    return {
        "method": method,
        "base_value_log_odds": round(base_value, 5),
        "drivers": drivers[:top_k],
    }


def score_customer(
    customer: Dict[str, Any],
    threshold: float | None = None,
    include_explanation: bool = True,
    top_k_drivers: int = 6,
) -> Dict[str, Any]:
    """Score a single customer and return probability, risk tier, flag, and SHAP drivers."""
    pipeline, metadata = load_model_bundle()
    active_threshold = float(metadata["optimal_f1_threshold"] if threshold is None else threshold)

    cleaned = validate_customer_input(customer)
    df_row = pd.DataFrame([cleaned])
    prob = float(pipeline.predict_proba(df_row)[0, 1])
    risk_tier = _classify_risk_tier(prob)
    flag = int(prob >= active_threshold)

    result: Dict[str, Any] = {
        "churn_probability": round(prob, 4),
        "churn_probability_pct": round(prob * 100.0, 2),
        "churn_flag": flag,
        "threshold_used": round(active_threshold, 3),
        "risk_tier": risk_tier,
        "recommended_action": _recommended_action(prob, cleaned),
        "model_name": metadata["best_model_name"],
        "input_profile": cleaned,
    }
    if include_explanation:
        result["local_explanation"] = explain_customer(cleaned, top_k=top_k_drivers)
    return result


def simulate_what_if(
    baseline_customer: Dict[str, Any],
    overrides: Dict[str, Any],
    threshold: float | None = None,
) -> Dict[str, Any]:
    """Compare baseline churn risk against a modified what-if scenario."""
    base_res = score_customer(baseline_customer, threshold=threshold, include_explanation=False)
    modified = {**base_res["input_profile"], **overrides}
    scen_res = score_customer(modified, threshold=threshold, include_explanation=True, top_k_drivers=6)

    delta = round(scen_res["churn_probability"] - base_res["churn_probability"], 4)
    return {
        "baseline": base_res,
        "scenario": scen_res,
        "applied_overrides": overrides,
        "probability_delta": delta,
        "probability_delta_pct_pts": round(delta * 100.0, 2),
        "risk_tier_change": f"{base_res['risk_tier']} -> {scen_res['risk_tier']}",
    }


def get_probability_distribution(bins: int = 20) -> Dict[str, Any]:
    """Return cohort churn probability histogram and summary quantiles from test set."""
    df = pd.read_csv(TEST_PREDICTIONS_PATH)
    probs = df["ChurnProbability"].to_numpy()
    counts, edges = np.histogram(probs, bins=bins, range=(0.0, 1.0))

    tier_counts = df["RiskTier"].value_counts().to_dict()
    return {
        "n_customers": int(len(df)),
        "mean_probability": round(float(probs.mean()), 4),
        "median_probability": round(float(np.median(probs)), 4),
        "p90_probability": round(float(np.percentile(probs, 90)), 4),
        "risk_tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        "histogram": {
            "counts": [int(c) for c in counts],
            "bin_edges": [round(float(e), 4) for e in edges],
        },
        "actual_churn_by_tier": (
            df.groupby("RiskTier")["ActualExited"].mean().round(4).to_dict()
        ),
    }


def get_feature_importance(top_n: int = 15) -> List[Dict[str, Any]]:
    """Return global feature importance records (SHAP + native model importance)."""
    df = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(top_n)
    return df.to_dict(orient="records")


def get_model_summary() -> Dict[str, Any]:
    """Return full model metadata, comparison table, threshold curve, and explainability summary."""
    with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(EXPLAINABILITY_SUMMARY_PATH, "r", encoding="utf-8") as f:
        explainability = json.load(f)
    thresholds = pd.read_csv(THRESHOLD_CSV_PATH).to_dict(orient="records")
    return {
        "metadata": metadata,
        "model_comparison": metrics,
        "threshold_analysis": thresholds,
        "explainability": explainability,
    }
