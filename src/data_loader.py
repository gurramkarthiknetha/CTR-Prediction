"""
Data loader for the Avazu CTR dataset.

Handles large CSV files efficiently via chunked reading and memory optimization.
"""

import os
import pandas as pd
from src.utils import logger, reduce_mem_usage, DATA_RAW, DATA_PROCESSED, ensure_dir

# Columns that are useful for modelling
SELECTED_COLUMNS = [
    "id", "click", "hour", "C1", "banner_pos",
    "site_id", "site_domain", "site_category",
    "app_id", "app_domain", "app_category",
    "device_id", "device_ip", "device_model", "device_type", "device_conn_type",
    "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
]


def load_raw_data(
    filename: str = "train.csv",
    nrows: int | None = None,
    chunksize: int | None = 500_000,
) -> pd.DataFrame:
    """
    Load raw Avazu training data from ``data/raw/``.

    Parameters
    ----------
    filename : str
        Name of the CSV inside ``data/raw/``.
    nrows : int or None
        Limit the total number of rows (useful for quick experiments).
    chunksize : int or None
        If set, reads data in chunks to avoid memory issues.

    Returns
    -------
    pd.DataFrame
    """
    filepath = os.path.join(DATA_RAW, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Download it with: kaggle competitions download -c avazu-ctr-prediction "
            "and place the CSV files inside data/raw/"
        )

    logger.info("Loading data from %s …", filepath)

    if chunksize is not None:
        chunks = []
        rows_read = 0
        for chunk in pd.read_csv(filepath, chunksize=chunksize, usecols=SELECTED_COLUMNS):
            chunk = reduce_mem_usage(chunk, verbose=False)
            chunks.append(chunk)
            rows_read += len(chunk)
            logger.info("  … read %d rows so far", rows_read)
            if nrows is not None and rows_read >= nrows:
                break
        df = pd.concat(chunks, ignore_index=True)
        if nrows is not None:
            df = df.head(nrows)
    else:
        df = pd.read_csv(filepath, nrows=nrows, usecols=SELECTED_COLUMNS)
        df = reduce_mem_usage(df)

    logger.info("Loaded %d rows × %d cols", *df.shape)
    return df


def save_processed_data(df: pd.DataFrame, filename: str = "processed_train.csv") -> str:
    """Save a processed DataFrame to ``data/processed/``."""
    ensure_dir(DATA_PROCESSED)
    path = os.path.join(DATA_PROCESSED, filename)
    df.to_csv(path, index=False)
    logger.info("Processed data saved → %s", path)
    return path


def load_processed_data(filename: str = "processed_train.csv") -> pd.DataFrame:
    """Load a previously saved processed DataFrame."""
    path = os.path.join(DATA_PROCESSED, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed file not found at {path}")
    df = pd.read_csv(path)
    logger.info("Loaded processed data from %s (%d rows × %d cols)", path, *df.shape)
    return df


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Load a small sample for testing
    data = load_raw_data(nrows=10_000)
    print(data.head())
    print(data.info())
