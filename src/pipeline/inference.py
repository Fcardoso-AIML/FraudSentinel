"""Shared inference preprocessing and scoring functions used by API and tests."""

import numpy as np
import pandas as pd
from scipy import sparse


def preprocess_records(df_raw: pd.DataFrame, metadata: dict, onehot_encoder, frequency_maps: dict):
    """Transform raw records into model-ready sparse matrix."""

    df = df_raw.copy()

    expected_cols = metadata["num_cols"] + metadata["cat_cols"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = np.nan

    xnum = df[metadata["num_cols"]].copy()
    for col, med in metadata["num_medians"].items():
        xnum[col] = xnum[col].fillna(med)
    xnum = xnum.astype(np.float32)
    xnum_sp = sparse.csr_matrix(xnum.to_numpy())

    strat = metadata["strategy"]
    xcat = df[metadata["cat_cols"]].copy().drop(columns=strat["drop"], errors="ignore")

    cat_parts = []

    if strat["onehot"] and onehot_encoder is not None:
        ohe_block = xcat[strat["onehot"]].fillna("MISSING").astype(str)
        cat_parts.append(onehot_encoder.transform(ohe_block))

    if strat["freq"]:
        freq_arr = np.zeros((len(df), len(strat["freq"])), dtype=np.float32)
        for j, col in enumerate(strat["freq"]):
            fmap = frequency_maps[col]
            freq_arr[:, j] = xcat[col].astype(str).map(fmap).fillna(0.0).to_numpy()
        cat_parts.append(sparse.csr_matrix(freq_arr))

    if cat_parts:
        xcat_sp = sparse.hstack(cat_parts).tocsr()
    else:
        xcat_sp = sparse.csr_matrix((len(df), 0), dtype=np.float32)

    return sparse.hstack([xnum_sp, xcat_sp]).tocsr()


def score_records(df_raw: pd.DataFrame, runtime: dict) -> pd.DataFrame:
    """Return anomaly scores and threshold decisions for raw records."""

    x = preprocess_records(
        df_raw,
        runtime["metadata"],
        runtime["onehot_encoder"],
        runtime["frequency_maps"],
    )
    scores = -runtime["model"].score_samples(x)
    threshold = float(runtime["metadata"]["threshold"]["value"])
    flags = (scores >= threshold).astype(int)

    return pd.DataFrame({"anomaly_score": scores, "is_anomaly": flags})
