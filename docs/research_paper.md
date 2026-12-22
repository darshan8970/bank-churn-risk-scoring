# Predictive Modeling and Risk Scoring for European Retail Bank Customer Churn

**Context:** Unified Mentor Analytics Initiative · European Banking Sector Reference Study (2025)  
**Dataset:** `European_Bank.csv` (`N = 10,000` retail customers, 14 raw attributes, 2025 snapshot)  
**Primary Objective:** Transition retail banking retention from reactive attrition reporting to proactive, calibrated, and explainable customer churn risk scoring.

---

## Abstract

Retail customer churn erodes deposit stability, Customer Lifetime Value (CLV), and cross-sell revenue across European banking institutions. Using a clean, representative portfolio of 10,000 European retail banking customers (France, Germany, Spain; overall churn rate **20.37%**), this study develops and benchmarks five predictive classification models—Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and LightGBM—augmented with domain-engineered behavioral and relationship-strength features. **Gradient Boosting** achieves the strongest out-of-sample discrimination (**ROC-AUC = 0.8670**, **PR-AUC = 0.7168**, **Brier Score = 0.0996**, 5-fold CV ROC-AUC = `0.8617 ± 0.0094`). Threshold optimization demonstrates how banks can reduce false alarms (`Precision = 0.7871`, `FPR = 3.33%` at `t = 0.50`) or maximize balanced churn capture (`F1 = 0.6307`, `Recall = 0.7174`, `Precision = 0.5626` at `t = 0.24`). Exact TreeSHAP attribution and Partial Dependence Plots (PDPs) confirm that **product utilization (`NumOfProducts`)**, **customer age (`Age`)**, **active membership (`IsActiveMember`)**, **gender**, **account balance**, and **engineered interaction/ratio features** dominate churn risk.

---

## 1. Introduction & Problem Statement

Traditional churn analytics explain *why* customers left after account closure. Modern retail banking requires **early, quantitative risk signals** before attrition occurs so retention budgets are directed toward persuadable, high-risk accounts rather than broad, costly campaigns. Three operational gaps motivate this study:

1. **Lack of accurate churn prediction models** capable of capturing nonlinear interactions between engagement, product depth, and demographics.
2. **Absence of calibrated risk probabilities (0–1)** to prioritize outreach capacity and quantify portfolio exposure.
3. **Limited interpretability**, which hinders regulatory governance, fair-treatment reviews, and relationship-manager trust.

---

## 2. Dataset Overview & Data Quality

The raw dataset (`data/European_Bank.csv`) contains **10,000** records across **14** columns with:
- **Missing values:** 0 across all columns.
- **Duplicate rows:** 0.
- **Temporal scope:** Constant `Year = 2025` (dropped prior to modeling alongside identifier columns `CustomerId` and `Surname`).
- **Target balance (`Exited`):** **7,963 retained (79.63%)** vs **2,037 churned (20.37%)**.

### Summary of Key Numeric Features

| Feature | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| CreditScore | 650.53 | 96.65 | 652.00 | 350.00 | 850.00 |
| Age | 38.92 | 10.49 | 37.00 | 18.00 | 92.00 |
| Tenure (years) | 5.01 | 2.89 | 5.00 | 0.00 | 10.00 |
| Balance (EUR) | 76,485.89 | 62,397.41 | 97,198.54 | 0.00 | 250,898.09 |
| NumOfProducts | 1.53 | 0.58 | 1.00 | 1.00 | 4.00 |
| EstimatedSalary (EUR) | 100,090.24 | 57,510.49 | 100,193.92 | 11.58 | 199,992.48 |

*Zero-balance share:* **36.17%** of accounts carry a zero balance.

---

## 3. Exploratory Data Analysis (EDA)

Generated figures:
- [eda_churn_segments.png](../reports/figures/eda_churn_segments.png)
- [eda_distributions.png](../reports/figures/eda_distributions.png)
- [eda_correlation_heatmap.png](../reports/figures/eda_correlation_heatmap.png)

### Key Segment Findings

| Dimension | Segment | Customers | Churned | Churn Rate |
|---|---|---:|---:|---:|
| **Geography** | Germany | 2,509 | 814 | **32.44%** |
| | Spain | 2,477 | 413 | 16.67% |
| | France | 5,014 | 810 | 16.15% |
| **Activity** | Inactive (`IsActiveMember = 0`) | 4,849 | 1,302 | **26.85%** |
| | Active (`IsActiveMember = 1`) | 5,151 | 735 | 14.27% |
| **Products** | 1 Product | 5,084 | 1,409 | 27.71% |
| | 2 Products | 4,590 | 348 | **7.58%** |
| | 3 Products | 266 | 220 | **82.71%** |
| | 4 Products | 60 | 60 | **100.00%** |
| **Gender** | Female | 4,543 | 1,139 | **25.07%** |
| | Male | 5,457 | 898 | 16.46% |
| **Age Band** | 18–29 | 1,641 | 124 | 7.56% |
| | 30–39 | 4,346 | 473 | 10.88% |
| | 40–49 | 2,618 | 806 | 30.79% |
| | 50–59 | 869 | 487 | **56.04%** |
| | 60+ | 526 | 147 | 27.95% |
| **Balance Status** | Positive Balance (`> 0`) | 6,383 | 1,537 | 24.08% |
| | Zero Balance (`= 0`) | 3,617 | 500 | 13.82% |

**Core Behavioral Insights:**
1. **The "Two-Product Sweet Spot":** Customers holding exactly 2 products churn at just **7.58%**, whereas single-product customers churn at **27.71%** and holders of 3–4 products exhibit severe attrition (**82.71%–100.00%**), signaling potential product complexity, poor fit, or involuntary bundling friction.
2. **Mid-to-Late Career Peak:** Churn rises steeply after age 40, peaking at **56.04%** in the 50–59 cohort (mean churner age **44.84** vs retained **37.41**).
3. **Engagement Protection:** Active membership nearly halves churn (**14.27%** vs **26.85%**).
4. **Germany Structural Risk:** German customers churn at approximately **2×** the rate of French and Spanish customers (**32.44%** vs **16.15%** and **16.67%**).
5. **Deposit Value at Risk:** Churned customers hold higher average balances (**EUR 91,108.54**) than retained customers (**EUR 72,745.30**), magnifying the financial impact of each lost account.

---

## 4. Analytical Methodology & Feature Engineering

### 4.1 Preprocessing (`src/preprocessing.py`)
- Dropped non-informative columns: `CustomerId`, `Surname`, `Year` (constant `2025`).
- One-hot encoded `Geography` (`France`, `Germany`, `Spain`) and `Gender` (`Female`, `Male`) inside a scikit-learn `ColumnTransformer`.
- Median/mode imputation safeguards built into pipelines for robust production inference.
- `StandardScaler` applied to numerical features for Logistic Regression; unscaled tree-ready features used for tree/boosting models.

### 4.2 Domain Feature Engineering
Six features were engineered inside a reusable `BankChurnFeatureEngineer` transformer:
1. `BalanceToSalaryRatio = Balance / (EstimatedSalary + 1)` — wallet share / deposit concentration relative to income.
2. `ProductDensity = NumOfProducts / (Tenure + 1)` — rate of product adoption over relationship lifespan.
3. `EngagementProductInteraction = IsActiveMember * NumOfProducts` — active multi-product depth.
4. `AgeTenureInteraction = Age * Tenure` — lifecycle-relationship maturity.
5. `ZeroBalanceFlag` — indicator for zero-balance accounts (`Balance == 0`).
6. `TenureToAgeRatio = Tenure / max(Age, 1)` — share of customer adult life spent with the bank.

### 4.3 Validation Strategy
- **Stratified Train–Test Split:** 80% training (`n = 8,000`, churn rate `20.37%`) / 20% hold-out test (`n = 2,000`, churn rate `20.35%`).
- **Stratified 5-Fold Cross-Validation** on the training split to quantify variance and prevent overfitting.
- Fixed `RANDOM_STATE = 42` for full reproducibility.

---

## 5. Model Benchmarking & Evaluation

### 5.1 Comparative Performance (Hold-Out Test Set, `t = 0.50`)

| Model | CV ROC-AUC (5-Fold) | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score | Brier Score | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **0.8617 ± 0.0094** | **0.8670** | **0.7168** | **0.8680** | **0.7871** | 0.4816 | 0.5976 | **0.0996** | **0.0333** |
| Random Forest | 0.8564 ± 0.0125 | 0.8627 | 0.6972 | 0.8315 | 0.5732 | 0.6732 | 0.6192 | 0.1255 | 0.1281 |
| LightGBM | 0.8568 ± 0.0132 | 0.8583 | 0.7028 | 0.8665 | 0.7672 | 0.4939 | 0.6009 | 0.1023 | 0.0383 |
| Decision Tree | 0.8282 ± 0.0086 | 0.8413 | 0.6532 | 0.7625 | 0.4518 | **0.7838** | 0.5732 | 0.1517 | 0.2429 |
| Logistic Regression | 0.7682 ± 0.0211 | 0.7767 | 0.4935 | 0.6985 | 0.3734 | 0.7101 | 0.4894 | 0.1944 | 0.3045 |

Generated figure: [model_roc_pr_curves.png](../reports/figures/model_roc_pr_curves.png)

**Selection Rationale:** Gradient Boosting outperforms Logistic Regression by **+9.03 percentage points in ROC-AUC** and **+22.33 percentage points in PR-AUC**, while achieving the **lowest Brier Score (0.0996)**—indicating superior probability calibration for financial risk scoring.

### 5.2 Threshold Optimization (False Positive Control vs Churn Capture)

| Operating Mode | Threshold | Accuracy | Precision | Recall | F1-Score | TP | FP | FN | TN | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conservative / Low False-Alarm | `0.50` | 0.8680 | **0.7871** | 0.4816 | 0.5976 | 196 | **53** | 211 | 1,540 | **3.33%** |
| Balanced / Optimal F1 | `0.24` | 0.8290 | 0.5626 | **0.7174** | **0.6307** | **292** | 227 | **115** | 1,366 | 14.25% |

Generated figure: [best_model_threshold_cm.png](../reports/figures/best_model_threshold_cm.png)

### 5.3 Risk-Tier Calibration (Hold-Out Test Cohort, `n = 2,000`)

| Risk Tier | Probability Band | Customers | Actual Churn Rate |
|---|---|---:|---:|
| **Low** | `0.00 – 0.30` | 1,570 | **9.17%** |
| **Medium** | `0.30 – 0.60` | 242 | **42.56%** |
| **High** | `0.60 – 1.00` | 188 | **85.11%** |

The strong monotonic separation across tiers (`9.2% → 42.6% → 85.1%`) confirms operational readiness for tiered retention workflows.

---

## 6. Model Explainability (SHAP & Partial Dependence)

Because the top model is scikit-learn `GradientBoostingClassifier` and the environment uses `LightGBM 4.7.0` (without external `shap` binary dependency), exact Shapley additive contributions were computed via **surrogate LightGBM exact TreeSHAP (`pred_contrib=True`)**, cross-validated against model-agnostic **permutation importance (ROC-AUC drop)** on the raw hold-out features.

Generated figures:
- [shap_feature_importance.png](../reports/figures/shap_feature_importance.png)
- [shap_beeswarm.png](../reports/figures/shap_beeswarm.png)
- [partial_dependence_plots.png](../reports/figures/partial_dependence_plots.png)

### Top 10 Global Drivers (Mean |SHAP| Log-Odds Impact)

| Rank | Feature | Mean \|SHAP\| | Type |
|---:|---|---:|---|
| 1 | `NumOfProducts` | **0.7643** | Raw Behavioral |
| 2 | `Age` | **0.7183** | Raw Demographic |
| 3 | `IsActiveMember` | **0.2898** | Raw Behavioral |
| 4 | `Gender_Female` | 0.2254 | One-Hot Demographic |
| 5 | `Balance` | 0.1657 | Raw Financial |
| 6 | `BalanceToSalaryRatio` | 0.1544 | **Engineered Ratio** |
| 7 | `Geography_Germany` | 0.1505 | One-Hot Geographic |
| 8 | `TenureToAgeRatio` | 0.1458 | **Engineered Ratio** |
| 9 | `EngagementProductInteraction` | 0.1445 | **Engineered Interaction** |
| 10 | `CreditScore` | 0.1145 | Raw Financial |

Three of the six engineered features (`BalanceToSalaryRatio`, `TenureToAgeRatio`, and `EngagementProductInteraction`) rank in the **top 10** global drivers.

### Partial Dependence Highlights (Marginal Predicted Probability)
- **`NumOfProducts`:** `1 → 0.2657`, **`2 → 0.1096`**, `3 → 0.7597`, `4 → 0.8518`.
- **`IsActiveMember`:** Inactive `0 → 0.2671` vs Active `1 → 0.1610` (**−10.6 pp** marginal drop).
- **`Age`:** Near flat around `~0.095–0.103` for ages 20–34, rising sharply to **`0.5262`** at age 56 before declining at higher ages.
- **`Balance`:** Relatively moderate between EUR 45k–170k (`0.18–0.21`), rising steeply above EUR 195k (`0.29–0.49`).

---

## 7. Actionable Business Recommendations

1. **Prioritize Two-Product Conversion for Single-Product Accounts:** Offer low-friction bundles (e.g., fee-free savings + digital card) to single-product customers (`27.71%` churn) to move them into the sticky two-product band (`7.58%` churn).
2. **Audit 3+ Product Bundles:** High attrition among 3- and 4-product holders (`82.71%–100%`) warrants a root-cause product review for hidden fees, cross-sell friction, or mis-targeted bundling.
3. **Launch Mid-Career Retention Programs (Ages 40–59):** Deploy tailored wealth-planning check-ins and relationship-manager outreach ahead of the peak churn cliff (`30.79%–56.04%`).
4. **Target Digital Activation for Inactive Members:** Converting inactive customers to active status produces a **−10.6 pp** marginal reduction in predicted churn probability. In scenario simulations, combining activation with a second product can cut high-risk individual churn probabilities by over **40 percentage points** (e.g., `83.55% → 39.69%`).
5. **Germany Regional Taskforce:** Investigate local pricing, competitive offers, and service-level gaps driving Germany's **32.44%** churn rate—double that of France and Spain.
6. **Governance & Bias Monitoring:** Because demographic attributes (`Age`, `Gender_Female`, `Geography_Germany`) carry meaningful weight in statistical risk, retention interventions must remain strictly **supportive and beneficial** (offers, outreach, service upgrades)—never punitive or exclusionary—and should undergo periodic fairness audits.

---

## 8. Limitations & Future Work

- **Cross-sectional snapshot (`Year = 2025`):** Incorporating longitudinal monthly transaction sequences (e.g., balance decay velocity, login frequency) would further sharpen early-warning lead times.
- **No treatment-effect / uplift labels:** Observational data measures churn propensity rather than causal response to retention offers; future phases should adopt A/B-tested uplift modeling.
- **Regional balance:** Germany accounts for ~25% of records but ~40% of churners; local recalibration may benefit country-specific deployment.

---

## 9. Reproducibility

All metrics, figures, trained model artifacts, and the backend scoring API are generated reproducibly via:
```bash
python -m src.eda
python -m src.train
python -m src.explainability
```
