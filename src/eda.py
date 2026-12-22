"""Exploratory Data Analysis (EDA) for the European Bank Customer Churn dataset."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_SUMMARY_PATH, FIGURES_DIR, RAW_DATA_PATH, TARGET_COL
from src.preprocessing import engineer_features, load_raw_data


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def run_eda(data_path=RAW_DATA_PATH) -> dict:
    """Compute EDA statistics and generate summary figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data(data_path)
    df = engineer_features(raw_df)

    # Core dataset facts
    n_rows, n_cols = raw_df.shape
    churn_counts = raw_df[TARGET_COL].value_counts().sort_index().to_dict()
    churn_rate = float(raw_df[TARGET_COL].mean())

    # Segment churn rates
    geo_stats = (
        raw_df.groupby("Geography")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )
    gender_stats = (
        raw_df.groupby("Gender")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )
    active_stats = (
        raw_df.groupby("IsActiveMember")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )
    product_stats = (
        raw_df.groupby("NumOfProducts")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )
    card_stats = (
        raw_df.groupby("HasCrCard")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )

    age_bins = pd.cut(raw_df["Age"], bins=[17, 29, 39, 49, 59, 100], labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    age_band_stats = (
        raw_df.groupby(age_bins, observed=False)[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )

    zero_bal_stats = (
        df.groupby("ZeroBalanceFlag")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .rename(columns={"sum": "churned", "mean": "churn_rate"})
        .round(4)
        .to_dict(orient="index")
    )

    numeric_cols = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "BalanceToSalaryRatio",
        "ProductDensity",
        "EngagementProductInteraction",
        "AgeTenureInteraction",
        "ZeroBalanceFlag",
        "TenureToAgeRatio",
    ]
    summary_stats = df[numeric_cols].describe().round(3).to_dict()
    corr_with_target = (
        df[numeric_cols + [TARGET_COL]]
        .corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(4)
        .to_dict()
    )

    eda_summary = {
        "n_rows": int(n_rows),
        "n_raw_columns": int(n_cols),
        "missing_values_total": int(raw_df.isnull().sum().sum()),
        "duplicate_rows": int(raw_df.duplicated().sum()),
        "year_values": [int(v) for v in sorted(raw_df["Year"].unique())] if "Year" in raw_df.columns else [],
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "churn_rate": round(churn_rate, 4),
        "retention_rate": round(1.0 - churn_rate, 4),
        "mean_balance_churned": round(float(raw_df.loc[raw_df[TARGET_COL] == 1, "Balance"].mean()), 2),
        "mean_balance_retained": round(float(raw_df.loc[raw_df[TARGET_COL] == 0, "Balance"].mean()), 2),
        "mean_age_churned": round(float(raw_df.loc[raw_df[TARGET_COL] == 1, "Age"].mean()), 2),
        "mean_age_retained": round(float(raw_df.loc[raw_df[TARGET_COL] == 0, "Age"].mean()), 2),
        "zero_balance_share": round(float((raw_df["Balance"] == 0).mean()), 4),
        "geography_stats": {str(k): v for k, v in geo_stats.items()},
        "gender_stats": {str(k): v for k, v in gender_stats.items()},
        "activity_stats": {str(k): v for k, v in active_stats.items()},
        "product_stats": {str(k): v for k, v in product_stats.items()},
        "credit_card_stats": {str(k): v for k, v in card_stats.items()},
        "age_band_stats": {str(k): v for k, v in age_band_stats.items()},
        "zero_balance_stats": {str(k): v for k, v in zero_bal_stats.items()},
        "correlation_with_target": corr_with_target,
        "numeric_summary": summary_stats,
    }

    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # --- Figure 1: Churn Rate Overview across Key Segments ---
    sns.set_theme(style="whitegrid", font_scale=0.95)
    palette_primary = "#1f4e79"
    palette_accent = "#c0392b"

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle("Customer Churn Rates by Key Behavioral & Demographic Segments", fontsize=14, fontweight="bold", y=0.98)

    # Geography
    geo_df = raw_df.groupby("Geography")[TARGET_COL].mean().sort_values(ascending=False) * 100
    axes[0, 0].bar(geo_df.index, geo_df.values, color=[palette_accent, palette_primary, palette_primary], edgecolor="white")
    axes[0, 0].set_title("By Geography")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(geo_df.values):
        axes[0, 0].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    _style_axes(axes[0, 0])

    # Activity status
    act_df = raw_df.groupby("IsActiveMember")[TARGET_COL].mean() * 100
    act_labels = ["Inactive (0)", "Active (1)"]
    axes[0, 1].bar(act_labels, act_df.values, color=[palette_accent, "#2e7d32"], edgecolor="white")
    axes[0, 1].set_title("By Active Membership")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(act_df.values):
        axes[0, 1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    _style_axes(axes[0, 1])

    # Number of Products
    prod_df = raw_df.groupby("NumOfProducts")[TARGET_COL].mean() * 100
    colors_prod = [palette_primary, "#2e7d32", palette_accent, "#8e0000"]
    axes[1, 0].bar([str(x) for x in prod_df.index], prod_df.values, color=colors_prod[: len(prod_df)], edgecolor="white")
    axes[1, 0].set_title("By Number of Bank Products")
    axes[1, 0].set_xlabel("NumOfProducts")
    axes[1, 0].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(prod_df.values):
        axes[1, 0].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    _style_axes(axes[1, 0])

    # Age Bands
    age_df = raw_df.groupby(age_bins, observed=False)[TARGET_COL].mean() * 100
    axes[1, 1].bar(age_df.index.astype(str), age_df.values, color=palette_primary, edgecolor="white")
    axes[1, 1].set_title("By Age Band")
    axes[1, 1].set_xlabel("Age Group")
    axes[1, 1].set_ylabel("Churn Rate (%)")
    for i, v in enumerate(age_df.values):
        axes[1, 1].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    _style_axes(axes[1, 1])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURES_DIR / "eda_churn_segments.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Numeric Distributions (Churned vs Retained) ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Distribution Comparison: Retained (0) vs Churned (1)", fontsize=13, fontweight="bold")
    for ax, col, title in zip(
        axes,
        ["Age", "Balance", "CreditScore"],
        ["Customer Age (Years)", "Account Balance (EUR)", "Credit Score"],
    ):
        sns.kdeplot(data=raw_df, x=col, hue=TARGET_COL, common_norm=False, fill=True, alpha=0.25, palette={0: palette_primary, 1: palette_accent}, ax=ax)
        ax.set_title(title)
        ax.set_ylabel("Density")
        ax.legend(title="Exited", labels=["Churned (1)", "Retained (0)"])
        _style_axes(ax)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIGURES_DIR / "eda_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Correlation Heatmap (including engineered features) ---
    corr_cols = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "IsActiveMember",
        "EstimatedSalary",
        "BalanceToSalaryRatio",
        "ProductDensity",
        "EngagementProductInteraction",
        "AgeTenureInteraction",
        "ZeroBalanceFlag",
        TARGET_COL,
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.78},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Raw & Engineered Features vs Exited", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"EDA complete: {n_rows} rows, churn rate {churn_rate:.2%}. Saved summary & 3 figures.")
    return eda_summary


if __name__ == "__main__":
    run_eda()
