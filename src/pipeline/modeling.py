"""Model optimization and final training pipeline."""

import tempfile
from pathlib import Path

import mlflow
import numpy as np
import optuna
from sklearn.ensemble import IsolationForest

from .artifacts import save_bundle
from .config import PipelineConfig
from .data import build_time_split, load_raw_tables, merge_tables
from .metrics import evaluate_scores
from .preprocessing import (
    build_training_matrices,
    cat_diagnostics,
    choose_encoding_strategy,
    split_feature_types,
)


def run_training_pipeline(config: PipelineConfig) -> dict:
    """Run full pipeline from raw CSVs to trained model and metrics."""

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)

    tables = load_raw_tables(config.data_path)
    train_full, _ = merge_tables(
        tables["train_tx"],
        tables["train_id"],
        tables["test_tx"],
        tables["test_id"],
    )

    split = build_time_split(train_full, config.seconds_in_day, config.split_quantile)
    train_unsup = split["train_unsup"]
    val_window = split["val_window"]
    y_val = split["y_val"]

    drop_cols = ["isFraud", "TransactionID"]
    x_train_raw = train_unsup.drop(columns=drop_cols, errors="ignore")
    x_val_raw = val_window.drop(columns=drop_cols, errors="ignore")

    num_cols, cat_cols = split_feature_types(x_train_raw)
    diag = cat_diagnostics(x_train_raw, x_val_raw, cat_cols)
    strategy = choose_encoding_strategy(
        diag,
        max_onehot_unique=config.onehot_max_unique,
        drop_missing=config.drop_missing_threshold,
        drop_top=config.drop_top_threshold,
    )

    x_train_final, x_val_final, prep = build_training_matrices(
        x_train_raw,
        x_val_raw,
        num_cols,
        cat_cols,
        strategy,
    )

    rng = np.random.default_rng(config.random_seed)

    if x_train_final.shape[0] > config.max_train_rows_for_tuning:
        idx_tr = rng.choice(x_train_final.shape[0], size=config.max_train_rows_for_tuning, replace=False)
        xtr_tune = x_train_final[idx_tr]
    else:
        xtr_tune = x_train_final

    if x_val_final.shape[0] > config.max_val_rows_for_tuning:
        idx_va = rng.choice(x_val_final.shape[0], size=config.max_val_rows_for_tuning, replace=False)
        xva_tune = x_val_final[idx_va]
        yva_tune = y_val[idx_va]
    else:
        xva_tune = x_val_final
        yva_tune = y_val

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_samples": trial.suggest_int("max_samples", 128, 2048, log=True),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            "contamination": trial.suggest_float("contamination", 0.005, 0.08, log=True),
            "bootstrap": trial.suggest_categorical("bootstrap", [False, True]),
            "random_state": config.random_seed,
            "n_jobs": -1,
        }

        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)

            model = IsolationForest(**params)
            model.fit(xtr_tune)
            scores = -model.score_samples(xva_tune)

            metrics = evaluate_scores(yva_tune, scores)
            mlflow.log_metrics(metrics)

        return metrics["val_auc"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.random_seed),
        study_name="isolation_forest_tuning",
    )

    with mlflow.start_run(run_name="optuna_parent"):
        mlflow.log_param("n_trials", config.n_trials)
        mlflow.log_param("train_rows_for_tuning", int(xtr_tune.shape[0]))
        mlflow.log_param("val_rows_for_tuning", int(xva_tune.shape[0]))

        study.optimize(objective, n_trials=config.n_trials, show_progress_bar=False)

        mlflow.log_metric("best_auc", float(study.best_value))
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    best_params = dict(study.best_params)
    best_params["random_state"] = config.random_seed
    best_params["n_jobs"] = -1

    final_model = IsolationForest(**best_params)
    final_model.fit(x_train_final)
    val_scores = -final_model.score_samples(x_val_final)
    metrics = evaluate_scores(y_val, val_scores)

    with mlflow.start_run(run_name="final_model"):
        mlflow.log_params(best_params)
        mlflow.log_param("model_family", "isolation_forest")
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(final_model, artifact_path="isolation_forest_model")

        # Persist and attach the full deployment contract to the winning run.
        temp_bundle_dir = Path(tempfile.mkdtemp(prefix="iforest_bundle_"))
        bundle = save_bundle(
            artifacts_dir=str(temp_bundle_dir),
            model=final_model,
            preprocessing=prep,
            metrics=metrics,
            val_scores=val_scores,
            threshold_quantile=config.threshold_quantile,
        )
        mlflow.log_artifacts(bundle["artifacts_dir"], artifact_path="deployment_bundle")

    return {
        "model": final_model,
        "study": study,
        "metrics": metrics,
        "val_scores": val_scores,
        "y_val": y_val,
        "x_train_raw": x_train_raw,
        "x_val_raw": x_val_raw,
        "x_train_final": x_train_final,
        "x_val_final": x_val_final,
        "diag": diag,
        "preprocessing": prep,
        "best_params": best_params,
        "config": config,
    }
