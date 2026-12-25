"""Model loading for trained and compressed detectors."""
import json
from pathlib import Path

from ultralytics import YOLO

from src.utils.config import load_config, resolve


def best_weights(model_cfg: dict) -> Path:
    path = resolve(model_cfg["production_dir"]) / "best.pt"
    if not path.is_file():
        raise FileNotFoundError(f"No trained model at {path}. Run the train stage first.")
    return path


def serving_model() -> tuple[Path, str | None]:
    """Benchmark-selected model and its device, else best.pt."""
    cfg = load_config("model")
    selected = resolve(cfg["production_dir"]) / "selected.json"
    if selected.is_file():
        info = json.loads(selected.read_text())
        return resolve(info["path"]), info["device"]
    return best_weights(cfg), None


def load_detector(weights: str | Path) -> YOLO:
    return YOLO(str(weights), task="detect")
