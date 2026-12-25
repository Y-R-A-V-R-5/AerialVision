"""MLflow experiment logging."""
import os

from src.utils.config import load_config


def setup_mlflow() -> None:
    os.environ["MLFLOW_TRACKING_URI"] = load_config("model")["mlflow_uri"]
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "AerialVision"


def log_run(name: str, params: dict, metrics: dict) -> None:
    import mlflow
    setup_mlflow()
    mlflow.set_experiment("AerialVision")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
