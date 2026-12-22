# Aurelia — Predictive Modeling & Risk Scoring for Bank Customer Churn

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3+-2CE0B8)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-D8B168)

End-to-end machine learning system for **early-warning European retail bank customer churn prediction, calibrated risk scoring, exact TreeSHAP explainability, and live what-if retention simulation**—paired with a bespoke **3D animated Streamlit workspace (Aurelia)**.

---

## Highlights

- **Champion Model:** **Gradient Boosting** — **ROC-AUC `0.8670`** (5-fold CV `0.8617 ± 0.0094`), **PR-AUC `0.7168`**, **Brier Score `0.0996`**.
- **Leakage-Free Pipelines:** Imputation, domain feature engineering, one-hot encoding, and scaling run inside reusable scikit-learn `Pipeline` objects fit strictly on training data.
- **Operational Threshold Optimization:**
  - Conservative (`t = 0.50`): `Precision = 78.7%`, `FPR = 3.3%` (minimal false alarms).
  - Balanced optimal F1 (`t = 0.24`): `Recall = 71.7%`, `Precision = 56.3%`, `F1 = 0.6307`.
- **Calibrated Risk Tiers (Hold-out `n = 2,000`):**
  - **Low (`< 30%`):** 1,570 accounts · **`9.17%`** realized churn
  - **Medium (`30–60%`):** 242 accounts · **`42.56%`** realized churn
  - **High (`≥ 60%`):** 188 accounts · **`85.11%`** realized churn
- **Explainable AI:** Exact **TreeSHAP** local & global attributions, permutation importance, and Partial Dependence Plots (PDPs).
- **Bespoke 3D Animated UI (`app.py`):** Interactive draggable 3D rotating Risk Sphere reacting live to churn probability, count-up telemetry, animated diverging TreeSHAP force bars, and a counterfactual **What-If Retention Bridge**.

---

## Documentation & Deliverables

- **[Research Paper](docs/research_paper.md)** — Full EDA, feature engineering, 5-model benchmark, threshold analysis, TreeSHAP/PDP insights, and business recommendations.
- **[Executive Summary](docs/executive_summary.md)** — Stakeholder & regulatory brief tailored for the European banking context.
- **Interactive Dashboard:** Run locally via `streamlit run app.py` (or deploy directly on Streamlit Community Cloud using `app.py`).

---

## Key Visual Insights

### Model Discrimination (ROC & Precision-Recall)
![Model ROC and PR Curves](reports/figures/model_roc_pr_curves.png)

### Global Churn Drivers (Exact TreeSHAP Beeswarm)
![SHAP Summary Beeswarm](reports/figures/shap_beeswarm.png)

### EDA: Churn Rates by Segment
![EDA Churn Segments](reports/figures/eda_churn_segments.png)

---

## Model Benchmark Summary

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision (`0.50`) | Recall (`0.50`) | F1 (`0.50`) | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **0.8617 ± 0.0094** | **0.8670** | **0.7168** | **0.8680** | **0.7871** | 0.4816 | 0.5976 | **0.0996** |
| Random Forest | 0.8564 ± 0.0125 | 0.8627 | 0.6972 | 0.8315 | 0.5732 | 0.6732 | 0.6192 | 0.1255 |
| LightGBM | 0.8568 ± 0.0132 | 0.8583 | 0.7028 | 0.8665 | 0.7672 | 0.4939 | 0.6009 | 0.1023 |
| Decision Tree | 0.8282 ± 0.0086 | 0.8413 | 0.6532 | 0.7625 | 0.4518 | 0.7838 | 0.5732 | 0.1517 |
| Logistic Regression | 0.7682 ± 0.0211 | 0.7767 | 0.4935 | 0.6985 | 0.3734 | 0.7101 | 0.4894 | 0.1944 |

---

## Project Structure

```text
bank-churn-risk-scoring/
├── app.py                         # Aurelia 3D animated Streamlit frontend
├── .streamlit/config.toml         # Obsidian & brushed gold theme config
├── data/
│   └── European_Bank.csv          # Raw dataset (10,000 rows, 14 columns)
├── src/
│   ├── config.py                  # Paths, feature schema, risk tiers
│   ├── preprocessing.py           # Cleaning, 6 engineered features, ColumnTransformer
│   ├── eda.py                     # EDA summary JSON & visualizations
│   ├── train.py                   # Stratified 5-fold CV, 5 models, threshold tuning
│   ├── explainability.py          # Exact TreeSHAP, permutation importance, PDPs
│   └── scoring.py                 # UI-agnostic scoring & what-if simulation API
├── models/                        # Saved pipelines & model_metadata.json
├── reports/                       # Metrics JSON/CSV, SHAP cache, high-res figures
├── docs/
│   ├── research_paper.md
│   └── executive_summary.md
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/darshan8970/bank-churn-risk-scoring.git
cd bank-churn-risk-scoring
pip install -r requirements.txt

# Launch the 3D Streamlit dashboard
streamlit run app.py
```

### Reproduce the ML Pipeline (Optional)
All trained models and reports are committed, and can be regenerated end-to-end with:
```bash
python -m src.eda
python -m src.train
python -m src.explainability
```

---

## Backend Scoring API (`src/scoring.py`)

```python
from src.scoring import score_customer, simulate_what_if

profile = {
    "CreditScore": 619, "Geography": "Germany", "Gender": "Female",
    "Age": 48, "Tenure": 3, "Balance": 125000.0, "NumOfProducts": 1,
    "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 95000.0,
}

result = score_customer(profile)
scenario = simulate_what_if(profile, {"IsActiveMember": 1, "NumOfProducts": 2})
print(f"{result['churn_probability_pct']}% -> {scenario['scenario']['churn_probability_pct']}% ({scenario['probability_delta_pct_pts']} pp)")
```

---

## Governance & License

- Identifiers (`CustomerId`, `Surname`) and constant `Year=2025` are excluded prior to modeling.
- Demographic features reflect empirical statistical risk and are intended strictly for **supportive retention outreach**, not punitive action.
- Released under the [MIT License](LICENSE).
