# Financial Fraud Detection & Monitoring Platform - Walkthrough

This file explains the project intent and the concrete steps taken from notebook experimentation to deployable app.

## 1. Problem Framing

- Goal: detect rare anomalous events in tabular stream data.
- Constraint: class imbalance is strong (`3.4990%` positives in train), so ranking metrics are prioritized.

## 2. Data Assembly

- Joined transaction and identity tables.
- Observed shapes from notebook run:
  - Train tx: `(590540, 394)`
  - Train id: `(144233, 41)`
  - Train merged: `(590540, 434)`
  - Test merged: `(506691, 433)`

## 3. Time-Aware Split

- Kept chronology using `TransactionDT`.
- Built unsupervised training window + labeled validation window.

## 4. Feature Pipeline

- Numeric:
  - median imputation
  - float32 cast
- Categorical:
  - strategy selection from diagnostics
  - one-hot for low-cardinality columns
  - frequency encoding for selected columns
  - sparse matrix assembly

## 5. Model Selection

- Primary deployed model: `IsolationForest`
- Additional evaluated baseline: `Linear Autoencoder (TruncatedSVD)`
- Hyperparameter tuning for primary model: Optuna with MLflow nested runs.
- Target optimization metric: validation AUC.

## 6. Validation Results

- Final validation shape: `(58731, 487)`
- `val_auc`: `0.778328`
- `val_ap` / `val_pr_auc`: `0.115474`
- `precision_at_1pct`: `0.000000`
- `recall_at_1pct`: `0.000000`
- `precision_at_5pct`: `0.163488`
- `recall_at_5pct`: `0.217293`

## 7. Explainability

- Global and local diagnostics were generated in notebook flow.
- Example local score: sample `7444` anomaly score `0.779905`.

## 8. Artifact Contract

- Saved deployable bundle under `artifacts/iforest_bundle`:
  - `isolation_forest.joblib`
  - `onehot_encoder.joblib`
  - `frequency_maps.joblib`
  - `metadata.json`
- Deployed decision rule threshold from validation quantile:
  - quantile: `0.995`
  - value: `0.762536`

## 9. Serving Layer

- Built shared scoring logic in `src/pipeline/inference.py`.
- Added FastAPI service in `src/api/main.py`.
- Added Streamlit app in `streamlit_app.py` for interactive scoring and CSV export.

## 10. Monitoring Layer

- Added in-app monitoring dashboard in Streamlit:
  - observed vs expected anomaly-rate checks
  - score histogram and risk profile view
  - null-rate snapshot for incoming batches
  - numeric median-shift drift checks against training metadata
  - run history ledger for recent scoring batches

## 11. Docker + Hugging Face

- Configured `Dockerfile` for Space runtime on port `7860`.
- Docker starts Streamlit UI.
- Healthcheck uses Streamlit endpoint `/_stcore/health`.
- Readme front matter set for Hugging Face Docker Space (`sdk: docker`).

## 12. Repro Commands

```bash
pip install -r requirements.txt
python train.py
streamlit run streamlit_app.py --server.port 7860 --server.address 0.0.0.0
```
