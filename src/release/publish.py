"""Bundle the trained model and its measured reports for the web app."""
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone

from src.utils.config import load_config, log, resolve, save_json


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def release() -> None:
    model_cfg, pipe, data = (load_config(n) for n in ("model", "pipeline", "data"))
    prod, evals = resolve(model_cfg["production_dir"]), resolve(pipe["eval_dir"])
    out = resolve(load_config("app")["release_dir"])
    best = prod / "best.pt"
    if not best.is_file():
        raise FileNotFoundError("No trained model. Run the train stage first.")
    from src.models.detector import load_detector
    net = load_detector(best).model
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out / "model.pt")
    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    history = prod / "history.csv"
    rows = list(csv.DictReader(history.open())) if history.is_file() else []
    layers = [{"index": i, "type": m.type.split(".")[-1],
               "params": sum(p.numel() for p in m.parameters())}
              for i, m in enumerate(net.model)]
    save_json({
        "version": digest[:8], "sha256": digest,
        "released": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": read(prod / "metadata.json", {}),
        "classes": list(data["classes"].values()), "layers": layers,
        "total_params": sum(x["params"] for x in layers),
        "detection": {s: read(evals / f"detection_{s}.json") for s in ("val", "test")},
        "tracking": {s: read(evals / f"tracking_{s}.json") for s in ("val", "test")},
        "benchmark": read(evals / "benchmark.json", []),
        "history": rows,
    }, out / "model_card.json")
    log.info("Released %s to %s", digest[:8], out)
