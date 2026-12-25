"""Read measured reports for the pages. Missing data stays missing."""
import json

from app import config
from src.utils.config import load_config, resolve


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def card() -> dict | None:
    return read(config.RELEASE_DIR / "model_card.json")


def dataset() -> dict:
    folder = resolve(load_config("data")["processed"]) / "reports"
    return {"manifest": read(folder / "manifest.json", []), "issues": read(folder / "issues.json", []),
            "counts": read(folder / "class_counts.json", {})}


def samples() -> list[str]:
    return sorted(p.name for p in resolve("data/samples").glob("*.jpg"))[:12]


def evaluations() -> dict:
    """Latest detection and tracking reports, read directly from the evaluation folder."""
    folder = resolve(load_config("pipeline")["eval_dir"])
    return {p.stem: read(p) for p in sorted(folder.glob("*.json"))}


def plots() -> list[dict]:
    folder = resolve(load_config("pipeline")["eval_dir"])
    return [{"file": p.relative_to(folder).as_posix(),
             "title": f"{p.parent.name}: {p.stem.replace('_', ' ')}"}
            for p in sorted(folder.glob("detection_*/*.png"))
            if "curve" in p.stem.lower() or "matrix" in p.stem]
