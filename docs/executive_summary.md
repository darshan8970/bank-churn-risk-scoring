# Executive Summary: Predictive Bank Customer Churn Risk Scoring

**Prepared for:** Banking & Regulatory Stakeholders (European Banking Sector Reference Context)  
**Dataset Scope:** 10,000 Retail Banking Customers (France, Germany, Spain · 2025 Snapshot)  
**Core Finding:** **20.37%** annual churn rate, with churners holding **25.2% higher average balances** (EUR 91,109 vs EUR 72,745).

---

## Strategic Purpose

Unexpected retail deposit attrition threatens liquidity planning, revenue stability, and institutional competitiveness. This project delivers a **transparent, calibrated, early-warning churn risk scoring engine** that enables banks to move from reactive post-closure reporting to targeted, explainable, and proportionate customer retention.

## Key Empirical Highlights

| Metric | Result | Stakeholder Meaning |
|---|---|---|
| Best Model | **Gradient Boosting** | Selected over Logistic Regression, Decision Tree, Random Forest, and LightGBM |
| Discrimination (ROC-AUC) | **0.8670** (5-fold CV: `0.8617 ± 0.0094`) | Strong separation between likely churners and retained customers |
| Calibration (Brier Score) | **0.0996** | Reliable 0–1 probability estimates suitable for risk tiering |
| High-Risk Tier Realized Churn | **85.11%** (`n = 188`) | Accurately isolates the most acute attrition segment |
| Low-Risk Tier Realized Churn | **9.17%** (`n = 1,570`) | Protects scarce retention budgets from unnecessary outreach |
| False-Alarm Control (`t = 0.50`) | **Precision = 78.71%**, **FPR = 3.33%** | Minimizes wasted retention offers when capacity is tight |
| Balanced Capture (`t = 0.24`) | **Recall = 71.74%**, **F1 = 0.6307** | Captures nearly three-quarters of at-risk churners |

## Primary Structural Risk Drivers

Exact TreeSHAP attribution identifies three primary behavioral and demographic pillars:

1. **Product Depth & Complexity (`NumOfProducts`):** Two-product relationships are highly stable (**7.58%** churn), whereas single-product accounts (**27.71%**) and especially 3–4 product accounts (**82.71%–100.00%**) show severe attrition risk.
2. **Customer Lifecycle (`Age`):** Churn rises markedly after age 40, peaking at **56.04%** among ages 50–59.
3. **Active Engagement (`IsActiveMember`):** Active customers churn at nearly half the rate of inactive customers (**14.27%** vs **26.85%**).
4. **Geographic Concentration:** Germany experiences **32.44%** churn—roughly double France (**16.15%**) and Spain (**16.67%**).

## Regulatory, Fairness & Explainability Posture

- **Full Auditability:** Every individual risk score is accompanied by exact feature-level **TreeSHAP** drivers explaining *why* a customer was flagged, supporting internal model-risk validation and EU regulatory expectations for transparent automated decision support.
- **No Unjustified Identifiers:** `CustomerId`, `Surname`, and the constant `Year` field are excluded from modeling.
- **Beneficial-Use Guardrail:** Because demographic variables (`Age`, `Gender`, `Geography`) reflect observed statistical risk, model outputs must be restricted to **supportive retention actions** (service upgrades, proactive check-ins, fee reviews) and monitored periodically for disparate impact.
- **Human-in-the-Loop Ready:** The backend scoring module supports configurable decision thresholds so compliance and operations teams can adjust outreach sensitivity transparently.

## Priority Policy & Operational Recommendations

1. **Protect Multi-Product Fit:** Conduct product-suitability reviews for customers holding 3 or more products to eliminate fee friction or unintended mis-selling risks.
2. **Strengthen Engagement Standards:** Prioritize low-friction digital activation and relationship check-ins for dormant customers (`IsActiveMember = 0`), especially those with substantial deposits.
3. **Focus Regional Oversight on Germany:** Review market competitiveness, fee transparency, and service delivery behind the elevated **32.44%** churn rate.
4. **Transition to Tiered Retention Governance:** Adopt the validated Low (`<30%`), Medium (`30–60%`), and High (`≥60%`) risk bands with monthly calibration and fairness monitoring.

---

*Technical details, full EDA tables, cross-validation results, and explainability plots are documented in [research_paper.md](research_paper.md).*
