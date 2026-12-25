"""Shared configuration, logging and device helpers."""
import json
import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("aerialvision")


def load_config(name: str) -> dict[str, Any]:
    """Read config/<name>.yaml."""
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def resolve(path: str) -> Path:
    """Resolve a config path against the project root."""
    return ROOT / path


def device(requested: str = "auto") -> str:
    """Return a torch device string, falling back to CPU in auto mode."""
    import torch
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the driver and PyTorch build.")
    return requested


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float))
