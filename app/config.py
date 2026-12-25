"""Deployment settings: configs/app.yaml, overridable with environment variables."""
import os

from src.utils.config import load_config, resolve

CFG = load_config("app")
API_KEY = os.getenv("AERIAL_API_KEY") or None
MAX_UPLOAD_BYTES = int(os.getenv("AERIAL_MAX_UPLOAD_MB", CFG["max_upload_mb"])) * 1024 * 1024
MODE = os.getenv("AERIAL_MODE", CFG["deployment_mode"])
RELEASE_DIR = resolve(CFG["release_dir"])
PAGE_SIZE = 20
if MODE == "hybrid" and not API_KEY:
    raise RuntimeError("Hybrid mode requires AERIAL_API_KEY")
