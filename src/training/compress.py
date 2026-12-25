"""Export compressed variants of the trained detector."""
import shutil

from src.models.detector import best_weights, load_detector
from src.utils.common import ROOT, device, log, resolve, save_json


def compress(data_cfg: dict, model_cfg: dict, pipe: dict, exp: dict) -> None:
    source, dev = best_weights(model_cfg), device(model_cfg["device"])
    base = resolve(model_cfg["production_dir"])
    variants = {"pytorch": {"path": str(source.relative_to(ROOT)), "device": dev}}
    for name, opts in exp["compression"]["variants"].items():
        folder = base / name
        folder.mkdir(parents=True, exist_ok=True)
        weights = shutil.copy2(source, folder / "model.pt")  # separate folders avoid overwrites
        target = "cpu" if opts["format"] == "openvino" else dev
        try:
            path = load_detector(weights).export(
                imgsz=pipe["imgsz"], device=target,
                data=str(resolve(data_cfg["processed"]) / "yolo.yaml"), **opts)
            variants[name] = {"path": str(resolve(str(path)).relative_to(ROOT)), "device": target}
        except Exception as error:  # one unsupported backend must not stop the others
            log.warning("%s unavailable: %s", name, error)
    save_json(variants, base / "variants.json")
