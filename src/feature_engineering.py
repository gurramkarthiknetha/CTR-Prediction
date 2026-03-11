"""
Feature engineering for the Avazu CTR dataset.

Creates time features, categorical encodings, interaction features,
and statistical (group-level) features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.utils import logger


# =====================================================================
# 1. Time features
# =====================================================================

def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from the Avazu ``hour`` column.

    The column is encoded as YYMMDDHH (e.g. 14102100 → 2014-10-21 00:00).
    """
    df = df.copy()
    hour_str = df["hour"].astype(str).str.zfill(8)

    df["hour_of_day"] = hour_str.str[-2:].astype(np.int8)
    df["day"] = hour_str.str[4:6].astype(np.int8)
    df["weekday"] = pd.to_datetime(
        hour_str, format="%y%m%d%H", errors="coerce"
    ).dt.dayofweek.astype("Int8")
    df["is_weekend"] = (df["weekday"] >= 5).astype(np.int8)

    logger.info("Extracted time features: hour_of_day, day, weekday, is_weekend")
    return df


# =====================================================================
# 2. Categorical encoding
# =====================================================================

def label_encode(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Apply label encoding to the given columns. Returns df and encoder dict."""
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    for col in columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        logger.info("Label-encoded '%s' (%d classes)", col, len(le.classes_))
    return df, encoders


def frequency_encode(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace categories with their frequency (proportion)."""
    df = df.copy()
    for col in columns:
        freq = df[col].value_counts(normalize=True)
        df[f"{col}_freq"] = df[col].map(freq).astype(np.float32)
        logger.info("Frequency-encoded '%s'", col)
    return df


def target_encode(
    df: pd.DataFrame,
    columns: list[str],
    target: str = "click",
    smoothing: float = 10.0,
) -> pd.DataFrame:
    """
    Apply smoothed target (mean) encoding.

    smoothing controls the balance between category mean and global mean.
    """
    df = df.copy()
    global_mean = df[target].mean()
    for col in columns:
        agg = df.groupby(col)[target].agg(["mean", "count"])
        smooth = (agg["count"] * agg["mean"] + smoothing * global_mean) / (
            agg["count"] + smoothing
        )
        df[f"{col}_target_enc"] = df[col].map(smooth).astype(np.float32)
        logger.info("Target-encoded '%s' (smoothing=%.1f)", col, smoothing)
    return df


# =====================================================================
# 3. Interaction features
# =====================================================================

def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create pairwise interaction features."""
    df = df.copy()

    # device_type × banner_pos
    df["device_banner"] = (
        df["device_type"].astype(str) + "_" + df["banner_pos"].astype(str)
    )
    # site_category × device_type
    df["site_device"] = (
        df["site_category"].astype(str) + "_" + df["device_type"].astype(str)
    )

    logger.info("Created interaction features: device_banner, site_device")
    return df


# =====================================================================
# 4. Statistical / group features
# =====================================================================

def create_statistical_features(df: pd.DataFrame, target: str = "click") -> pd.DataFrame:
    """Compute group-level CTR statistics."""
    df = df.copy()

    for col in ["device_type", "site_category", "banner_pos"]:
        group_ctr = df.groupby(col)[target].mean()
        df[f"{col}_ctr"] = df[col].map(group_ctr).astype(np.float32)
        logger.info("Added %s_ctr (group mean CTR)", col)

    return df


# =====================================================================
# Pipeline
# =====================================================================

# Columns to label-encode (high-cardinality IDs)
LABEL_ENCODE_COLS = [
    "site_id", "site_domain", "app_id", "app_domain",
    "device_id", "device_ip", "device_model",
]

# Columns for frequency and target encoding
FREQ_ENCODE_COLS = ["site_category", "app_category", "device_type", "banner_pos"]
TARGET_ENCODE_COLS = ["site_category", "app_category", "device_type", "banner_pos"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pipeline."""
    logger.info("=== Feature engineering started ===")

    df = extract_time_features(df)
    df = create_interaction_features(df)
    df = create_statistical_features(df)
    df = frequency_encode(df, FREQ_ENCODE_COLS)
    df = target_encode(df, TARGET_ENCODE_COLS)

    # Label-encode remaining high-cardinality columns (+ interaction cols)
    le_cols = LABEL_ENCODE_COLS + ["device_banner", "site_device"]
    # Only encode columns that exist in the dataframe
    le_cols = [c for c in le_cols if c in df.columns]
    df, _ = label_encode(df, le_cols)

    # Drop the raw 'hour' column (replaced by time features)
    if "hour" in df.columns:
        df.drop(columns=["hour"], inplace=True)

    logger.info("=== Feature engineering completed ===")
    return df


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.preprocessing import preprocess

    data = load_raw_data(nrows=50_000)
    data = preprocess(data)
    data = engineer_features(data)
    print(data.head())
    print(data.columns.tolist())
