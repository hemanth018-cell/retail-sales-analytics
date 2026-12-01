"""Data loading and filtering utilities for Retail Sales Analytics."""

from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


@st.cache_data(show_spinner=False)
def load_orders() -> pd.DataFrame:
    """Load the feature-engineered Superstore orders dataset."""
    df = pd.read_csv(DATA_DIR / "feature_engineered_superstore.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"] = pd.to_datetime(df["Ship Date"])
    df["Order Year Month"] = df["Order Date"].dt.to_period("M").astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_customer_segments() -> pd.DataFrame:
    """Load precomputed RFM customer segments."""
    return pd.read_csv(DATA_DIR / "customer_segments.csv")


def filter_orders(
    df: pd.DataFrame,
    years: Iterable[int],
    regions: Iterable[str],
    categories: Iterable[str],
    segments: Iterable[str],
) -> pd.DataFrame:
    """Filter the orders dataframe by sidebar selections."""
    mask = (
        df["Order Year"].isin(list(years))
        & df["Region"].isin(list(regions))
        & df["Category"].isin(list(categories))
        & df["Segment"].isin(list(segments))
    )
    return df.loc[mask].copy()
