import pytest

from src.evaluation.benchmark import select
from src.inference import history
from src.inference.pipeline import ordered_frames


def test_frames_are_numeric_order_and_gaps_fail(tmp_path):
    for n in (10, 9, 11):
        (tmp_path / f"{n}.jpg").touch()
    assert [p.stem for p in ordered_frames(tmp_path)] == ["9", "10", "11"]
    (tmp_path / "13.jpg").touch()
    with pytest.raises(ValueError, match="missing"):
        ordered_frames(tmp_path)


def test_history_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_path", lambda: tmp_path / "runs.jsonl")
    history.append({"run_id": "a"})
    history.append({"run_id": "b"})
    assert [r["run_id"] for r in history.read_history()] == ["a", "b"]


def test_selection_respects_accuracy_budget():
    rows = [{"name": "pytorch", "mAP50_95": 0.30, "fps": 30},
            {"name": "fp16", "mAP50_95": 0.295, "fps": 60},
            {"name": "int8", "mAP50_95": 0.20, "fps": 90}]
    assert select(rows, 0.02)["name"] == "fp16"
