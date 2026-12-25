"""Fine-tune YOLO with resume, checkpointing and MLflow logging."""
import json
import os
import shutil

from ultralytics import settings

from src.models.detector import load_detector
from src.utils.config import device, log, resolve, save_json


def train_model(data_cfg: dict, cfg: dict, resume: bool = False) -> None:
    data = resolve(data_cfg["processed"]) / "yolo.yaml"
    if not data.is_file():
        raise FileNotFoundError("Run the prepare stage first.")
    tuned = resolve("artifacts/evaluations/tuning.json")
    if tuned.is_file():
        best = json.loads(tuned.read_text())["best"]
        cfg = {**cfg, "weights": best["weights"],
               "train": {**cfg["train"], "imgsz": best["imgsz"], "lr0": best["lr0"]}}
        log.info("Using tuned settings: %s", best)
    os.environ["MLFLOW_TRACKING_URI"] = cfg["mlflow_uri"]
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "AerialVision"
    settings.update({"mlflow": True})
    run_dir = resolve(cfg["output_dir"]) / cfg["run_name"]
    if resume:
        found = sorted(run_dir.parent.glob(f"{run_dir.name}*/weights/last.pt"), key=lambda f: f.stat().st_mtime)
        if not found:
            raise FileNotFoundError(f"Nothing to resume under {run_dir.parent}")
        last = found[-1]
        model = load_detector(last)
        model.train(resume=True)
    else:
        model = load_detector(cfg["weights"])
        model.train(data=str(data), device=device(cfg["device"]), project=str(run_dir.parent),
                    name=run_dir.name, exist_ok=False, **cfg["train"])
    actual = model.trainer.save_dir
    target = resolve(cfg["production_dir"])
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, target / "best.pt")
    history = actual / "results.csv"
    if history.is_file():
        shutil.copy2(history, target / "history.csv")
    save_json({"base_weights": cfg["weights"], "train": cfg["train"], "run_dir": str(actual)},
              target / "metadata.json")
    log.info("Best model exported to %s", target)
