"""Accuracy versus efficiency benchmark, model selection and tracker comparison."""
import json
import time
from pathlib import Path

import numpy as np

from src.evaluation.tracking_metrics import evaluate_tracking
from src.models.detector import load_detector
from src.utils.config import log, resolve, save_json
from src.utils.experiments import log_run


def select(rows: list[dict], max_drop: float) -> dict:
    """Fastest variant whose mAP stays within max_drop of the PyTorch baseline."""
    base = next(r for r in rows if r["name"] == "pytorch")
    ok = [r for r in rows if base["mAP50_95"] - r["mAP50_95"] <= max_drop]
    return max(ok, key=lambda r: r["fps"])


def size_mb(path: Path) -> float:
    files = path.rglob("*") if path.is_dir() else [path]
    return sum(f.stat().st_size for f in files if f.is_file()) / 1e6


def benchmark(data_cfg: dict, model_cfg: dict, pipe: dict, exp: dict) -> None:
    """Measured on val; the test split stays untouched for final reporting."""
    cfg, prod = exp["benchmark"], resolve(model_cfg["production_dir"])
    variants = json.loads((prod / "variants.json").read_text())
    data = resolve(data_cfg["processed"])
    images = sorted((data / "images" / "val").iterdir())[: cfg["images"]]
    rows = []
    for name, v in variants.items():
        try:
            path = resolve(v["path"])
            model = load_detector(path)
            kw = dict(imgsz=pipe["imgsz"], device=v["device"], verbose=False)
            for image in images[: cfg["warmup"]]:
                model.predict(str(image), **kw)
            times = []
            for image in images:
                start = time.perf_counter()
                model.predict(str(image), conf=pipe["conf"], **kw)
                times.append((time.perf_counter() - start) * 1000)
            m = load_detector(path).val(data=str(data / "yolo.yaml"), split="val", batch=1,
                                        plots=False, project=str(resolve(pipe["eval_dir"])), **kw)
            row = {"name": name, **v, "mAP50": m.box.map50, "mAP50_95": m.box.map,
                   "latency_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95)),
                   "fps": 1000 / float(np.mean(times)), "size_mb": size_mb(path)}
            rows.append(row)
            log_run(f"benchmark_{name}", {"device": v["device"]}, row)
        except Exception as error:
            log.warning("Benchmark of %s unavailable: %s", name, error)
    save_json(rows, resolve(pipe["eval_dir"]) / "benchmark.json")
    best = select(rows, cfg["max_map_drop"])
    save_json(best, prod / "selected.json")
    log.info("Selected for deployment: %s (%.1f FPS)", best["name"], best["fps"])


def compare_trackers(data_cfg: dict, model_cfg: dict, pipe: dict, exp: dict) -> None:
    results = {}
    for name, tracker in exp["trackers"].items():
        results[name] = evaluate_tracking(data_cfg, model_cfg, {**pipe, "tracker": tracker},
                                          "val", tag=f"tracker_{name}")
        log_run(f"tracker_{name}", tracker, results[name])
    save_json(results, resolve(pipe["eval_dir"]) / "tracker_comparison.json")
