---
title: Financial Fraud Detection & Monitoring Platform
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Financial Fraud Detection & Monitoring Platform

An end-to-end anomaly-detection project for tabular event data with a multi-model workflow: `IsolationForest` (deployed), plus a `TruncatedSVD` linear-autoencoder baseline for comparison, with Optuna tuning, MLflow tracking, reusable artifact bundles, FastAPI, and a Streamlit app.

## Project Goal

Detect unusual events in highly imbalanced transactional/IoT-like streams, then ship the exact same preprocessing + model + threshold contract into production scoring.

## Monitoring Scope

- Batch-level alert-rate monitoring against expected threshold policy.
- Score distribution and risk-band monitoring from latest scored data.
- Null-rate surveillance for incoming features.
- Numeric drift snapshot against training medians.
- Run history log in UI for operational tracking.

## Model Portfolio

- `IsolationForest` (primary and currently deployed)
- `Linear Autoencoder` via `TruncatedSVD` (evaluated baseline in experimentation notes)
- Current production bundle in this repo is `artifacts/iforest_bundle` (Isolation Forest contract)

## Key Outputs From `Notebook/testing.html`

- Train tx shape: `(590540, 394)`
- Train id shape: `(144233, 41)`
- Train merged shape: `(590540, 434)`
- Test merged shape: `(506691, 433)`
- Fraud prevalence in train: `3.4990%`
- MLflow experiment: `iot_anomaly_iso_optuna`
- Validation feature shape (final matrix): `(58731, 487)`
- Validation AUC: `0.778328`
- Validation AP / PR-AUC: `0.115474`
- Precision@1%: `0.000000`
- Recall@1%: `0.000000`
- Precision@5%: `0.163488`
- Recall@5%: `0.217293`
- Example anomaly score: sample `7444` -> `0.779905`
- Deployment threshold: quantile `0.995`, value `0.762536`
- Artifact directory: `artifacts/iforest_bundle`

## Repo Structure

- `train.py`: pipeline training CLI
- `src/pipeline/config.py`: training/deployment config
- `src/pipeline/data.py`: data load + merge + time split
- `src/pipeline/preprocessing.py`: feature prep and sparse matrix build
- `src/pipeline/modeling.py`: Optuna + MLflow + final model logging
- `src/pipeline/metrics.py`: AUC / PR-AUC / Precision@K / Recall@K
- `src/pipeline/artifacts.py`: save/load/select deployment bundles
- `src/pipeline/inference.py`: shared inference transform + score
- `src/api/main.py`: FastAPI `/health` and `/score`
- `streamlit_app.py`: Streamlit scoring UI
- `Dockerfile`: Hugging Face Spaces (Docker) runtime

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train And Save Bundle

```bash
python train.py
```

Expected bundle files in `artifacts/iforest_bundle`:

- `isolation_forest.joblib`
- `onehot_encoder.joblib`
- `frequency_maps.joblib`
- `metadata.json`

## Run FastAPI (optional)

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 7860
```

## Run Streamlit

```bash
streamlit run streamlit_app.py --server.port 7860 --server.address 0.0.0.0
```

## Hugging Face Spaces (Docker) Deployment

1. Create a new Hugging Face Space and select `Docker`.
2. Push this repository to that Space.
3. Ensure artifacts exist in the repo (`artifacts/iforest_bundle`) or MLflow run artifacts are available.
4. Set Space variables if needed:
   - `MLFLOW_TRACKING_URI` (default `file:/app/mlruns`)
   - `MLFLOW_EXPERIMENT_NAME` (default `iot_anomaly_iso_optuna`)
   - `MLFLOW_PRIMARY_METRIC` (default `val_pr_auc`)
   - `SELECT_MODEL_FROM_MLFLOW` (`1` to enable selector, `0` for local bundle only)

The Docker image runs:

- `streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0`

Health endpoint checked by container:

- `http://127.0.0.1:${PORT}/_stcore/health`
