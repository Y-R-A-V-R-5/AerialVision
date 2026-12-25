"""Stateful multi-object tracking shared by evaluation and inference."""
import tempfile
from pathlib import Path
from typing import Any, Iterator

import yaml

from src.models.detector import load_detector


class Tracker:
    """One instance per video, so IDs never leak between videos."""

    def __init__(self, weights: Path, cfg: dict, dev: str) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(cfg["tracker"], f)
        self.file = Path(f.name)  # read by ultralytics on the first frame
        self.model, self.cfg, self.dev, self.frames = load_detector(weights), cfg, dev, 0

    def update(self, image: Any) -> list[tuple[int, str, list[float]]]:
        """Return (track_id, class name, xywh top-left, confidence) for the next frame."""
        c = self.cfg
        r = self.model.track(image, persist=True, tracker=str(self.file), conf=c["conf"],
                             iou=c["iou"], imgsz=c["imgsz"], max_det=c["max_det"],
                             device=self.dev, verbose=False)[0]
        if self.frames == 0:  # tracker is built, so the temp file can go
            self.file.unlink(missing_ok=True)
        self.frames += 1
        if r.boxes.id is None:
            return []
        return [(int(t), r.names[int(k)], [a, b, x - a, y - b], s) for (a, b, x, y), t, k, s in
                zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def track_sequence(weights: Path, frames: list[tuple[int, Path]], cfg: dict,
                   dev: str) -> Iterator[tuple[int, list]]:
    tracker = Tracker(weights, cfg, dev)
    for number, path in frames:
        yield number, tracker.update(str(path))
