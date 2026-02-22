"""Configuration objects for training, tuning, and deployment."""

from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Main configuration used by the full pipeline."""

    data_path: str = "data/ieee-fraud-detection"
    random_seed: int = 42
    seconds_in_day: int = 86400
    split_quantile: float = 0.9
    mlflow_tracking_uri: str = "file:mlruns"
    mlflow_experiment_name: str = "iot_anomaly_iso_optuna"
    n_trials: int = 20
    max_train_rows_for_tuning: int = 150000
    max_val_rows_for_tuning: int = 120000
    onehot_max_unique: int = 5
    drop_missing_threshold: float = 0.9
    drop_top_threshold: float = 0.9
    threshold_quantile: float = 0.995
    artifacts_dir: str = "artifacts/iforest_bundle"
