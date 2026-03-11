"""
Data preprocessing for the Avazu CTR dataset.

Handles missing values, duplicates, dtype conversions, and class-imbalance checks.
"""

import pandas as pd
import numpy as np
from src.utils import logger


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        logger.info("No missing values found.")
    else:
        logger.info("Missing values:\n%s", missing)
        # Fill numeric with median, categorical with mode
        for col in missing.index:
            if df[col].dtype in ("object", "category"):
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)
        logger.info("Missing values imputed.")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    logger.info("Removed %d duplicate rows (%d → %d).", before - after, before, after)
    return df


def convert_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to appropriate dtypes.

    - The ``hour`` column in Avazu is encoded as YYMMDDHH (int).  We keep it as
      int for now; feature_engineering extracts time parts later.
    - High-cardinality string columns are converted to ``category``.
    """
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].astype("category")
        logger.info("Converted '%s' to category dtype.", col)

    # Ensure 'click' is int
    if "click" in df.columns:
        df["click"] = df["click"].astype(np.int8)
    return df


def check_class_imbalance(df: pd.DataFrame, target: str = "click") -> pd.Series:
    """Log and return class distribution of the target."""
    counts = df[target].value_counts()
    pcts = df[target].value_counts(normalize=True) * 100
    summary = pd.DataFrame({"count": counts, "percent": pcts.round(2)})
    logger.info("Class distribution for '%s':\n%s", target, summary)
    return counts


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline."""
    logger.info("=== Preprocessing started ===")
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = convert_dtypes(df)
    check_class_imbalance(df)
    logger.info("=== Preprocessing completed ===")
    return df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data_loader import load_raw_data

    data = load_raw_data(nrows=50_000)
    data = preprocess(data)
    print(data.dtypes)
