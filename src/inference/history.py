"""Append-only JSONL record of every inference run."""
import json
import threading

from src.utils.config import load_config, resolve

_lock = threading.Lock()


def _path():
    return resolve(load_config("app")["history_file"])


def append(record: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_history() -> list[dict]:
    path = _path()
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def find_run(run_id: str) -> dict | None:
    return next((r for r in read_history() if r["run_id"] == run_id), None)
