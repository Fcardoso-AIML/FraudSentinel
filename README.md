# IoT Anomaly Detection

The notebook workflow has been split into reusable modules.

## Structure

- `src/pipeline/config.py`: pipeline configuration
- `src/pipeline/data.py`: data loading and time split
- `src/pipeline/preprocessing.py`: diagnostics and feature matrix building
- `src/pipeline/modeling.py`: Optuna + MLflow training pipeline
- `src/pipeline/metrics.py`: AUC, PR-AUC, Precision@K, Recall@K
- `src/pipeline/explainability.py`: permutation and SHAP helpers
- `src/pipeline/artifacts.py`: save/load deployment bundle
- `src/pipeline/inference.py`: shared inference preprocessing and scoring
- `src/api/main.py`: FastAPI serving layer
- `train.py`: CLI training entrypoint

## Run Training

```bash
python train.py
```

## Serve API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## MLflow-Based Best Model Selection For Deployment

The API can automatically deploy the best model run from MLflow.

1. Run training/notebook so MLflow contains finished `final_model` runs.
2. Ensure each winning run has a `deployment_bundle` artifact (the training pipeline now logs this automatically).
3. Start API with MLflow selector enabled.

Environment variables:

- `MLFLOW_TRACKING_URI` (default: `file:/app/mlruns`)
- `MLFLOW_EXPERIMENT_NAME` (default: `iot_anomaly_iso_optuna`)
- `MLFLOW_PRIMARY_METRIC` (default: `val_pr_auc`)
- `SELECT_MODEL_FROM_MLFLOW` (`1` to enable, `0` to disable)

If MLflow selection fails, the API falls back to local bundle path:

- `artifacts/iforest_bundle`

## Hugging Face Docker Deployment

The included `Dockerfile` is ready for Hugging Face Spaces (Docker SDK):

- exposes port `7860`
- starts `uvicorn` on `${PORT}`
- performs `/health` check
- selects best run from MLflow by metric at startup
