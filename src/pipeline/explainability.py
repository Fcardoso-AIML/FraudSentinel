"""Global and local explainability helpers (permutation + SHAP)."""

import numpy as np
import pandas as pd


def permutation_importance_scores(model, x_matrix, feature_names, random_seed: int, sample_n: int = 12000, top_var_features: int = 120):
    """Compute permutation-style feature importance from score shifts."""

    rng = np.random.default_rng(random_seed)
    n = min(sample_n, x_matrix.shape[0])
    idx = rng.choice(x_matrix.shape[0], size=n, replace=False)
    x = x_matrix[idx].toarray()

    base_scores = -model.score_samples(x)
    variances = x.var(axis=0)
    candidate_idx = np.argsort(variances)[-top_var_features:]

    rows = []
    for j in candidate_idx:
        x_perm = x.copy()
        x_perm[:, j] = rng.permutation(x_perm[:, j])
        perm_scores = -model.score_samples(x_perm)
        delta = float(np.mean(np.abs(base_scores - perm_scores)))
        rows.append((j, feature_names[j], delta))

    return pd.DataFrame(rows, columns=["idx", "feature", "importance"]).sort_values("importance", ascending=False).reset_index(drop=True)


def local_counterfactual_scores(model, x_matrix, feature_names, important_df: pd.DataFrame, random_seed: int, top_n: int = 15):
    """Compute local explanation by baseline-replacement deltas."""

    scores = -model.score_samples(x_matrix)
    target_idx = int(np.argmax(scores))

    x0 = x_matrix[target_idx].toarray().astype(np.float32)
    s0 = float(-model.score_samples(x0)[0])

    rng = np.random.default_rng(random_seed)
    sample_n = min(12000, x_matrix.shape[0])
    sample_idx = rng.choice(x_matrix.shape[0], size=sample_n, replace=False)
    x_sample = x_matrix[sample_idx].toarray()
    baseline = x_sample.mean(axis=0)

    rows = []
    for j in important_df.head(top_n)["idx"].tolist():
        x_cf = x0.copy()
        x_cf[0, j] = baseline[j]
        s_cf = float(-model.score_samples(x_cf)[0])
        rows.append((feature_names[j], s0 - s_cf))

    local_df = pd.DataFrame(rows, columns=["feature", "delta"])
    local_df["abs_delta"] = local_df["delta"].abs()
    local_df = local_df.sort_values("abs_delta", ascending=False).reset_index(drop=True)
    return target_idx, s0, local_df


def compute_shap_summary(model, x_matrix, feature_names, random_seed: int, sample_n: int = 1500):
    """Compute SHAP summary table on a sampled dense matrix."""

    import shap

    rng = np.random.default_rng(random_seed)
    n = min(sample_n, x_matrix.shape[0])
    idx = rng.choice(x_matrix.shape[0], size=n, replace=False)
    x = x_matrix[idx].toarray()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x)

    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[0])
    else:
        shap_arr = np.asarray(shap_values)

    shap_global = np.mean(np.abs(shap_arr), axis=0)
    shap_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": shap_global})
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return {"explainer": explainer, "x": x, "shap_values": shap_arr, "summary": shap_df}
