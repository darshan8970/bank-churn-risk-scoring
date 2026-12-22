"""Data loading, cleaning, feature engineering, and preprocessing pipelines."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_CATEGORICAL_FEATURES,
    ALL_NUMERIC_FEATURES,
    NON_INFORMATIVE_COLS,
    RAW_DATA_PATH,
    TARGET_COL,
)


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw European Bank churn CSV dataset."""
    df = pd.read_csv(path)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven behavioral and relationship-strength features.

    Engineered features:
    - BalanceToSalaryRatio: Balance / (EstimatedSalary + 1.0)
    - ProductDensity: NumOfProducts / (Tenure + 1.0)
    - EngagementProductInteraction: IsActiveMember * NumOfProducts
    - AgeTenureInteraction: Age * Tenure
    - ZeroBalanceFlag: 1 if Balance == 0 else 0
    - TenureToAgeRatio: Tenure / max(Age, 1)
    """
    out = df.copy()

    # Drop non-informative columns if present (safe for inference DataFrames too)
    cols_to_drop = [c for c in NON_INFORMATIVE_COLS if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    salary = pd.to_numeric(out["EstimatedSalary"], errors="coerce")
    balance = pd.to_numeric(out["Balance"], errors="coerce")
    tenure = pd.to_numeric(out["Tenure"], errors="coerce")
    num_products = pd.to_numeric(out["NumOfProducts"], errors="coerce")
    is_active = pd.to_numeric(out["IsActiveMember"], errors="coerce")
    age = pd.to_numeric(out["Age"], errors="coerce")

    out["BalanceToSalaryRatio"] = balance / (salary.clip(lower=0) + 1.0)
    out["ProductDensity"] = num_products / (tenure.clip(lower=0) + 1.0)
    out["EngagementProductInteraction"] = is_active * num_products
    out["AgeTenureInteraction"] = age * tenure
    out["ZeroBalanceFlag"] = (balance.fillna(0) == 0).astype(int)
    out["TenureToAgeRatio"] = tenure / age.clip(lower=1)

    return out


class BankChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer applying domain feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BankChurnFeatureEngineer expects a pandas DataFrame.")
        return engineer_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(ALL_NUMERIC_FEATURES + ALL_CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical features.

    Parameters
    ----------
    scale_numeric:
        If True, standardize numeric features (used for linear models).
        For tree-based models scaling is optional, though harmless.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ALL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_full_preprocessing_pipeline(scale_numeric: bool = True) -> Pipeline:
    """Return a Pipeline combining feature engineering and ColumnTransformer."""
    return Pipeline(
        steps=[
            ("feature_engineer", BankChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
        ]
    )


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a raw dataframe into modeling input features X and target y."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    return X, y


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted modeling Pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())
