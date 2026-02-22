"""Artifact persistence and loading helpers."""

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
from mlflow.tracking import MlflowClient


def save_bundle(
    artifacts_dir: str,
    model,
    preprocessing: dict,
    metrics: dict,
    val_scores,
    threshold_quantile: float,
) -> dict:
    """Persist model and preprocessing contract for API inference."""

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    threshold_value = float(np.quantile(np.asarray(val_scores), threshold_quantile))

    joblib.dump(model, out_dir / "isolation_forest.joblib")
    joblib.dump(preprocessing.get("onehot_encoder"), out_dir / "onehot_encoder.joblib")
    joblib.dump(preprocessing.get("freq_maps", {}), out_dir / "frequency_maps.joblib")

    metadata = {
        "num_cols": preprocessing["num_cols"],
        "cat_cols": preprocessing["cat_cols"],
        "strategy": preprocessing["strategy"],
        "num_medians": preprocessing["num_medians"],
        "threshold": {"quantile": threshold_quantile, "value": threshold_value},
        "model_metrics": metrics,
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {"artifacts_dir": str(out_dir), "threshold": threshold_value}


def load_bundle(artifacts_dir: str) -> dict:
    """Load model and preprocessing contract from artifact directory."""

    base = Path(artifacts_dir)
    return {
        "model": joblib.load(base / "isolation_forest.joblib"),
        "onehot_encoder": joblib.load(base / "onehot_encoder.joblib"),
        "frequency_maps": joblib.load(base / "frequency_maps.joblib"),
        "metadata": json.loads((base / "metadata.json").read_text(encoding="utf-8")),
    }


def select_best_run_with_bundle(
    tracking_uri: str,
    experiment_name: str,
    primary_metric: str = "val_pr_auc",
    bundle_artifact_path: str = "deployment_bundle",
) -> str:
    """Return the best finished run id that contains a deployment bundle artifact."""

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"MLflow experiment not found: {experiment_name}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{primary_metric} DESC"],
        max_results=200,
    )

    for run in runs:
        artifacts = client.list_artifacts(run.info.run_id, path=bundle_artifact_path)
        names = {item.path.split("/")[-1] for item in artifacts}
        has_bundle = {"metadata.json", "isolation_forest.joblib", "frequency_maps.joblib"}.issubset(names)
        if has_bundle:
            return run.info.run_id

    raise ValueError(
        f"No finished runs with '{bundle_artifact_path}' artifacts were found in experiment '{experiment_name}'."
    )


def materialize_bundle_from_run(
    tracking_uri: str,
    run_id: str,
    output_dir: str,
    bundle_artifact_path: str = "deployment_bundle",
) -> str:
    """Download a deployment bundle artifact from MLflow and return local bundle directory."""

    mlflow.set_tracking_uri(tracking_uri)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=bundle_artifact_path,
        dst_path=str(output),
    )
    return str(Path(downloaded))


def select_and_materialize_best_bundle(
    tracking_uri: str,
    experiment_name: str,
    output_dir: str,
    primary_metric: str = "val_pr_auc",
    bundle_artifact_path: str = "deployment_bundle",
) -> dict:
    """Select best run by metric and download its deployment bundle locally."""

    run_id = select_best_run_with_bundle(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        primary_metric=primary_metric,
        bundle_artifact_path=bundle_artifact_path,
    )
    bundle_dir = materialize_bundle_from_run(
        tracking_uri=tracking_uri,
        run_id=run_id,
        output_dir=output_dir,
        bundle_artifact_path=bundle_artifact_path,
    )

    return {"run_id": run_id, "bundle_dir": bundle_dir}
