"""FastAPI service for anomaly scoring with shared pipeline inference code."""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline.artifacts import load_bundle, select_and_materialize_best_bundle
from src.pipeline.inference import score_records


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "iforest_bundle"
SELECTED_BUNDLE_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "selected_bundle"


class ScoreRequest(BaseModel):
    """Input payload containing one or more raw records."""

    records: list[dict[str, Any]] = Field(..., min_length=1)


class ScoreItem(BaseModel):
    """Single scoring output item."""

    anomaly_score: float
    is_anomaly: int


class ScoreResponse(BaseModel):
    """Batch scoring response."""

    threshold: float
    n_records: int
    results: list[ScoreItem]


app = FastAPI(title="Financial Fraud Detection & Monitoring Platform API", version="1.2.0")
RUNTIME: dict[str, Any] = {}


@app.on_event("startup")
def startup_event() -> None:
    """Load model artifacts once when API starts, preferring MLflow-selected best run."""

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:mlruns")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "iot_anomaly_iso_optuna")
    primary_metric = os.getenv("MLFLOW_PRIMARY_METRIC", "val_pr_auc")
    use_mlflow_selector = os.getenv("SELECT_MODEL_FROM_MLFLOW", "1").lower() in {"1", "true", "yes"}

    if use_mlflow_selector:
        try:
            selection = select_and_materialize_best_bundle(
                tracking_uri=tracking_uri,
                experiment_name=experiment_name,
                output_dir=str(SELECTED_BUNDLE_DIR),
                primary_metric=primary_metric,
                bundle_artifact_path="deployment_bundle",
            )
            RUNTIME.update(load_bundle(selection["bundle_dir"]))
            RUNTIME["selected_run_id"] = selection["run_id"]
            RUNTIME["selected_metric"] = primary_metric
            return
        except Exception:
            # Fall back to local bundle when MLflow selection is unavailable.
            pass

    if not ARTIFACT_DIR.exists():
        raise FileNotFoundError(f"Artifact directory not found: {ARTIFACT_DIR}")
    RUNTIME.update(load_bundle(str(ARTIFACT_DIR)))


@app.get("/health")
def health() -> dict[str, str]:
    """Return service readiness."""

    ready = "yes" if RUNTIME else "no"
    return {
        "status": "ok",
        "ready": ready,
        "selected_run_id": str(RUNTIME.get("selected_run_id", "")),
        "selection_metric": str(RUNTIME.get("selected_metric", "")),
    }


@app.post("/score", response_model=ScoreResponse)
def score(payload: ScoreRequest) -> ScoreResponse:
    """Score a batch of records and return anomaly decisions."""

    if not RUNTIME:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")

    frame = pd.DataFrame(payload.records)
    if frame.empty:
        raise HTTPException(status_code=400, detail="No records provided")

    out = score_records(frame, RUNTIME)
    threshold = float(RUNTIME["metadata"]["threshold"]["value"])

    results = [
        ScoreItem(anomaly_score=float(row.anomaly_score), is_anomaly=int(row.is_anomaly))
        for row in out.itertuples(index=False)
    ]
    return ScoreResponse(threshold=threshold, n_records=len(results), results=results)
