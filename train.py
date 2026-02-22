"""CLI entrypoint for end-to-end training, tuning, and artifact export."""

from src.pipeline.artifacts import save_bundle
from src.pipeline.config import PipelineConfig
from src.pipeline.modeling import run_training_pipeline


def main() -> None:
    """Run training pipeline and persist deployment bundle."""

    config = PipelineConfig()
    result = run_training_pipeline(config)

    bundle = save_bundle(
        artifacts_dir=config.artifacts_dir,
        model=result["model"],
        preprocessing=result["preprocessing"],
        metrics=result["metrics"],
        val_scores=result["val_scores"],
        threshold_quantile=config.threshold_quantile,
    )

    print("Training complete")
    print("Metrics:", result["metrics"])
    print("Artifacts:", bundle)


if __name__ == "__main__":
    main()
