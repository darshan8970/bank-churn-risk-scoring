"""Central configuration for the Bank Customer Churn Risk Scoring project."""

from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "European_Bank.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

# Modeling constants
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_COL = "Exited"

# Columns dropped before modeling (identifiers / constant year)
NON_INFORMATIVE_COLS = ["CustomerId", "Surname", "Year"]

# Raw modeling input features (expected by the backend scoring engine)
RAW_NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
RAW_CATEGORICAL_FEATURES = ["Geography", "Gender"]
RAW_INPUT_FEATURES = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

# Engineered features added in src/preprocessing.py
ENGINEERED_NUMERIC_FEATURES = [
    "BalanceToSalaryRatio",
    "ProductDensity",
    "EngagementProductInteraction",
    "AgeTenureInteraction",
    "ZeroBalanceFlag",
    "TenureToAgeRatio",
]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ALL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES

# Risk tier thresholds (churn probability)
RISK_TIERS = {
    "Low": (0.0, 0.30),
    "Medium": (0.30, 0.60),
    "High": (0.60, 1.01),
}

# Allowed categorical values (for validation / UI dropdowns)
VALID_GEOGRAPHIES = ["France", "Germany", "Spain"]
VALID_GENDERS = ["Female", "Male"]

# Artifact paths
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
METRICS_CSV_PATH = REPORTS_DIR / "model_metrics.csv"
METRICS_JSON_PATH = REPORTS_DIR / "model_metrics.json"
CV_RESULTS_PATH = REPORTS_DIR / "cv_results.json"
THRESHOLD_CSV_PATH = REPORTS_DIR / "threshold_analysis.csv"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
EXPLAINABILITY_SUMMARY_PATH = REPORTS_DIR / "explainability_summary.json"
SHAP_CACHE_PATH = REPORTS_DIR / "shap_cache.npz"
