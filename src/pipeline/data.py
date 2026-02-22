"""Data loading and time-aware splitting utilities."""

import pandas as pd


def load_raw_tables(data_path: str) -> dict:
    """Load transaction and identity tables for train and test."""

    train_tx = pd.read_csv(f"{data_path}/train_transaction.csv")
    train_id = pd.read_csv(f"{data_path}/train_identity.csv")
    test_tx = pd.read_csv(f"{data_path}/test_transaction.csv")
    test_id = pd.read_csv(f"{data_path}/test_identity.csv")

    return {
        "train_tx": train_tx,
        "train_id": train_id,
        "test_tx": test_tx,
        "test_id": test_id,
    }


def merge_tables(train_tx: pd.DataFrame, train_id: pd.DataFrame, test_tx: pd.DataFrame, test_id: pd.DataFrame) -> tuple:
    """Merge transaction and identity tables on TransactionID."""

    train_full = train_tx.merge(train_id, on="TransactionID", how="left")
    test_full = test_tx.merge(test_id, on="TransactionID", how="left")
    return train_full, test_full


def build_time_split(train_full: pd.DataFrame, seconds_in_day: int, split_quantile: float) -> dict:
    """Create time-aware unsupervised train set and labeled validation set."""

    frame = train_full.copy()
    frame["day"] = (frame["TransactionDT"] // seconds_in_day).astype(int)

    cut_day = frame["day"].quantile(split_quantile)
    train_window = frame[frame["day"] <= cut_day].copy()
    val_window = frame[frame["day"] > cut_day].copy()
    train_unsup = train_window[train_window["isFraud"] == 0].copy()

    return {
        "cut_day": cut_day,
        "train_window": train_window,
        "val_window": val_window,
        "train_unsup": train_unsup,
        "y_val": val_window["isFraud"].astype(int).values,
    }
