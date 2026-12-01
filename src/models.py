"""Lightweight ML pipelines for interactive Sales and Profit prediction."""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = [
    "Ship Mode",
    "Segment",
    "Region",
    "State",
    "Category",
    "Sub-Category",
    "Season",
]

NUMERIC_FEATURES = [
    "Quantity",
    "Discount",
    "Order Month",
    "Order Quarter",
    "Shipping Duration",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


@dataclass
class ModelBundle:
    """Trained sales and profit prediction pipelines with holdout metrics."""

    sales_pipeline: Pipeline
    profit_pipeline: Pipeline
    metrics: Dict[str, Dict[str, float]]


def month_to_season(month: int) -> str:
    """Map calendar month (1-12) to the dataset's Season label."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _build_pipeline() -> Pipeline:
    """Construct a compact preprocessing + RandomForest pipeline suitable for 512MB RAM hosts."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=60,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", regressor)])


def _evaluate(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics on holdout predictions."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


@st.cache_resource(show_spinner="Training lightweight prediction models...")
def load_model_bundle(df: pd.DataFrame) -> ModelBundle:
    """Train and cache lightweight Sales and Profit pipelines on order-level features."""
    X = df[ALL_FEATURES].copy()
    y_sales = df["Sales"]
    y_profit = df["Profit"]

    X_train, X_test, ys_train, ys_test, yp_train, yp_test = train_test_split(
        X, y_sales, y_profit, test_size=0.2, random_state=42
    )

    sales_pipeline = _build_pipeline()
    sales_pipeline.fit(X_train, ys_train)
    sales_metrics = _evaluate(ys_test, sales_pipeline.predict(X_test))

    profit_pipeline = _build_pipeline()
    profit_pipeline.fit(X_train, yp_train)
    profit_metrics = _evaluate(yp_test, profit_pipeline.predict(X_test))

    return ModelBundle(
        sales_pipeline=sales_pipeline,
        profit_pipeline=profit_pipeline,
        metrics={"sales": sales_metrics, "profit": profit_metrics},
    )


def predict_order(bundle: ModelBundle, features: Dict[str, object]) -> Dict[str, float]:
    """Predict Sales, Profit, and implied Profit Margin for a single order specification."""
    input_df = pd.DataFrame([features])[ALL_FEATURES]
    pred_sales = max(0.0, float(bundle.sales_pipeline.predict(input_df)[0]))
    pred_profit = float(bundle.profit_pipeline.predict(input_df)[0])
    margin_pct = (pred_profit / pred_sales * 100.0) if pred_sales > 0 else 0.0
    return {
        "sales": pred_sales,
        "profit": pred_profit,
        "margin_pct": margin_pct,
    }


def simulate_discount_curve(
    bundle: ModelBundle, base_features: Dict[str, object]
) -> pd.DataFrame:
    """Simulate predicted Sales and Profit across discount levels from 0% to 80%."""
    discounts = [round(d * 0.05, 2) for d in range(17)]
    rows = []
    for disc in discounts:
        row = dict(base_features)
        row["Discount"] = disc
        rows.append(row)

    sim_df = pd.DataFrame(rows)[ALL_FEATURES]
    sales_preds = np.maximum(0.0, bundle.sales_pipeline.predict(sim_df))
    profit_preds = bundle.profit_pipeline.predict(sim_df)
    return pd.DataFrame(
        {
            "Discount (%)": [int(round(d * 100)) for d in discounts],
            "Predicted Sales ($)": sales_preds,
            "Predicted Profit ($)": profit_preds,
        }
    )
