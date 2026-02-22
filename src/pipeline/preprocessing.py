"""Feature diagnostics, encoding strategy, and matrix construction."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder


def split_feature_types(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical groups."""

    num_cols = frame.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = frame.select_dtypes(exclude=["int64", "float64"]).columns.tolist()
    return num_cols, cat_cols


def cat_diagnostics(train_df: pd.DataFrame, val_df: pd.DataFrame, cat_features: list[str]) -> pd.DataFrame:
    """Compute per-categorical diagnostics used for strategy selection."""

    rows = []
    for col in cat_features:
        tr = train_df[col]
        va = val_df[col]

        n_unique = tr.nunique(dropna=True)
        missing_rate = tr.isna().mean()

        vc = tr.value_counts(dropna=False, normalize=True)
        top_rate = float(vc.iloc[0]) if len(vc) else 1.0

        train_cats = set(tr.dropna().astype(str).unique().tolist())
        val_cats = set(va.dropna().astype(str).unique().tolist())
        unknown_rate = 0.0 if len(val_cats) == 0 else len(val_cats - train_cats) / len(val_cats)

        rows.append(
            {
                "feature": col,
                "n_unique": int(n_unique),
                "missing_rate": float(missing_rate),
                "top_rate": float(top_rate),
                "unknown_rate": float(unknown_rate),
            }
        )

    return pd.DataFrame(rows).sort_values("n_unique", ascending=False).reset_index(drop=True)


def choose_encoding_strategy(
    diag_df: pd.DataFrame,
    max_onehot_unique: int,
    drop_missing: float,
    drop_top: float,
) -> dict:
    """Map each categorical feature to one-hot, frequency, or drop."""

    strategy = {"onehot": [], "freq": [], "drop": []}

    for _, row in diag_df.iterrows():
        feature = row["feature"]
        n_unique = row["n_unique"]
        missing_rate = row["missing_rate"]
        top_rate = row["top_rate"]

        if missing_rate > drop_missing and top_rate > drop_top:
            strategy["drop"].append(feature)
        elif n_unique <= max_onehot_unique:
            strategy["onehot"].append(feature)
        else:
            strategy["freq"].append(feature)

    return strategy


def build_training_matrices(
    x_train_raw: pd.DataFrame,
    x_val_raw: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    strategy: dict,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, dict]:
    """Build final sparse train/val matrices and preprocessing artifacts."""

    xtr_num = x_train_raw[num_cols].copy()
    xva_num = x_val_raw[num_cols].copy()

    num_medians = xtr_num.median().to_dict()
    xtr_num = xtr_num.fillna(num_medians).astype(np.float32)
    xva_num = xva_num.fillna(num_medians).astype(np.float32)

    xtr_num_sp = sparse.csr_matrix(xtr_num.to_numpy())
    xva_num_sp = sparse.csr_matrix(xva_num.to_numpy())

    xtr_cat = x_train_raw[cat_cols].copy().drop(columns=strategy["drop"], errors="ignore")
    xva_cat = x_val_raw[cat_cols].copy().drop(columns=strategy["drop"], errors="ignore")

    cat_train_parts = []
    cat_val_parts = []

    ohe = None
    if strategy["onehot"]:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        tr_ohe_raw = xtr_cat[strategy["onehot"]].fillna("MISSING").astype(str)
        va_ohe_raw = xva_cat[strategy["onehot"]].fillna("MISSING").astype(str)
        cat_train_parts.append(ohe.fit_transform(tr_ohe_raw))
        cat_val_parts.append(ohe.transform(va_ohe_raw))

    freq_maps = {}
    if strategy["freq"]:
        tr_freq = np.zeros((len(xtr_cat), len(strategy["freq"])), dtype=np.float32)
        va_freq = np.zeros((len(xva_cat), len(strategy["freq"])), dtype=np.float32)

        for j, col in enumerate(strategy["freq"]):
            freq_map = xtr_cat[col].value_counts(dropna=False) / len(xtr_cat)
            freq_maps[col] = {str(k): float(v) for k, v in freq_map.to_dict().items()}
            tr_freq[:, j] = xtr_cat[col].map(freq_map).fillna(0.0).to_numpy()
            va_freq[:, j] = xva_cat[col].map(freq_map).fillna(0.0).to_numpy()

        cat_train_parts.append(sparse.csr_matrix(tr_freq))
        cat_val_parts.append(sparse.csr_matrix(va_freq))

    if cat_train_parts:
        xtr_cat_sp = sparse.hstack(cat_train_parts).tocsr()
        xva_cat_sp = sparse.hstack(cat_val_parts).tocsr()
    else:
        xtr_cat_sp = sparse.csr_matrix((len(x_train_raw), 0), dtype=np.float32)
        xva_cat_sp = sparse.csr_matrix((len(x_val_raw), 0), dtype=np.float32)

    x_train_final = sparse.hstack([xtr_num_sp, xtr_cat_sp]).tocsr()
    x_val_final = sparse.hstack([xva_num_sp, xva_cat_sp]).tocsr()

    feature_names = num_cols.copy()
    if ohe is not None:
        feature_names.extend(ohe.get_feature_names_out(strategy["onehot"]).tolist())
    feature_names.extend([f"freq::{c}" for c in strategy["freq"]])

    artifacts = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "strategy": strategy,
        "num_medians": {k: float(v) for k, v in num_medians.items()},
        "freq_maps": freq_maps,
        "onehot_encoder": ohe,
        "feature_names": feature_names,
    }
    return x_train_final, x_val_final, artifacts
