"""Latency-aware hyperparameter search."""
from src.models.detector import load_detector
from src.utils.config import device, log, resolve, save_json
from src.utils.experiments import setup_mlflow


def tune(data_cfg: dict, model_cfg: dict, exp: dict) -> None:
    from ultralytics import settings
    setup_mlflow()
    settings.update({"mlflow": True})
    t, results = exp["tuning"], []
    for i, trial in enumerate(t["trials"]):
        params = {**model_cfg["train"], **{k: v for k, v in trial.items() if k != "weights"},
                  "epochs": t["epochs"], "fraction": t["fraction"]}
        model = load_detector(trial["weights"])
        m = model.train(data=str(resolve(data_cfg["processed"]) / "yolo.yaml"),
                        device=device(model_cfg["device"]), name=f"trial_{i}",
                        project=str(resolve(model_cfg["output_dir"]) / "tune"), **params)
        ms = m.speed["inference"]
        results.append({**trial, "mAP50_95": m.box.map, "inference_ms": ms,
                        "score": m.box.map - t["latency_weight"] * ms})
    best = max(results, key=lambda r: r["score"])
    save_json({"best": best, "trials": results}, resolve("artifacts/evaluations/tuning.json"))
    log.info("Best trial: %s", best)
