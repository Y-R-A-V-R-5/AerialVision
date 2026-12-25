"""Video or frame-folder inference. Shared by the CLI and the web app."""
import hashlib
import re
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

import cv2
import imageio

from src.inference.history import append
from src.utils.config import device, load_config, resolve


def frame_number(path: Path) -> int:
    digits = re.findall(r"\d+", path.stem)
    if not digits:
        raise ValueError(f"Frame name has no number: {path.name}")
    return int(digits[-1])


def ordered_frames(folder: Path) -> list[Path]:
    """Frames in numeric order. Duplicate or missing numbers are errors."""
    paths = [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not paths:
        raise ValueError("No JPG or PNG frames found")
    numbered = sorted((frame_number(p), p) for p in paths)
    numbers = [n for n, _ in numbered]
    if len(set(numbers)) != len(numbers):
        raise ValueError("Duplicate frame numbers")
    missing = numbers[-1] - numbers[0] + 1 - len(numbers)
    if missing:
        raise ValueError(f"{missing} frames are missing from the sequence")
    return [p for _, p in numbered]


def open_source(source: Path, default_fps: float):
    """Return (fps, frame count, frame iterator) without loading everything."""
    if source.is_dir():
        paths = ordered_frames(source)
        return default_fps, len(paths), (cv2.imread(str(p)) for p in paths)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source.name}")

    def frames():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap.get(cv2.CAP_PROP_FPS) or default_fps, max(total, 0), frames()


def version_of(weights: Path) -> str:
    """Short content hash of a model file or export folder."""
    digest = hashlib.sha256()
    for part in sorted(weights.rglob("*")) if weights.is_dir() else [weights]:
        if part.is_file():
            digest.update(part.read_bytes())
    return digest.hexdigest()[:8]


def draw(frame, tracks, trails, number: int) -> None:
    for tid, cls, (x, y, w, h), score in tracks:
        color = (tid * 37 % 200 + 55, tid * 17 % 200 + 55, tid * 97 % 200 + 55)
        cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
        cv2.putText(frame, f"{cls} #{tid} {score:.2f}", (int(x), int(y) - 3), 0, 0.4, color)
        trails[tid].append((int(x + w / 2), int(y + h / 2)))
        points = list(trails[tid])
        for a, b in zip(points, points[1:]):
            cv2.line(frame, a, b, color, 1)
    counts = ", ".join(f"{k}:{v}" for k, v in Counter(t[1] for t in tracks).items())
    cv2.putText(frame, f"frame {number} | objects {len(tracks)} | {counts}", (10, 25), 0, 0.6,
                (255, 255, 255), 2)


def resource_usage(dev: str) -> dict:
    """CPU and GPU figures where the libraries can provide them."""
    usage = {}
    try:
        import psutil
        usage["cpu_percent"] = psutil.cpu_percent()
    except ImportError:
        pass
    if dev != "cpu":
        import torch
        usage["gpu_peak_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    return usage


def run_inference(source: Path, run_id: str | None = None, name: str | None = None,
                  overrides: dict | None = None,
                  progress: Callable[[int, int], None] | None = None) -> dict:
    """Track one source, write an annotated MP4 and record the run."""
    from src.models.detector import serving_model
    from src.models.tracker import Tracker

    app, pipe = load_config("app"), load_config("pipeline")
    o = overrides or {}
    pipe["conf"] = o.get("conf", pipe["conf"])
    if o.get("tracker"):
        pipe["tracker"] = dict(load_config("experiment")["trackers"][o["tracker"]])
    for key in ("track_buffer", "match_thresh"):
        if o.get(key) is not None:
            pipe["tracker"][key] = o[key]
    run_id = run_id or uuid4().hex[:12]
    record = {"run_id": run_id, "timestamp": datetime.now(timezone.utc).isoformat(),
              "input": name or source.name, "source": "frames" if source.is_dir() else "video",
              "status": "failed", "conf": pipe["conf"],
              "tracker": pipe["tracker"]["tracker_type"]}
    out = resolve(app["predictions_dir"]) / f"{run_id}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        weights, dev = serving_model()
        dev = dev or device(load_config("model")["device"])
        tracker = Tracker(weights, pipe, dev)
        fps, total, frames = open_source(source, app["default_fps"])
        trails = defaultdict(lambda: deque(maxlen=app["trail_length"]))
        seen, boxes, count, infer_time, size = {}, 0, 0, 0.0, None
        resource_usage("cpu")  # first psutil call only starts the measurement window
        start = time.perf_counter()
        with imageio.get_writer(out, fps=fps, codec="libx264", macro_block_size=2) as writer:
            for count, frame in enumerate(frames, 1):
                if frame is None:
                    raise ValueError(f"Frame {count} cannot be read")
                if size and frame.shape != size:
                    raise ValueError(f"Frame {count} has a different size")
                size = frame.shape
                t0 = time.perf_counter()
                tracks = tracker.update(frame)
                infer_time += time.perf_counter() - t0
                boxes += len(tracks)
                seen.update({t[0]: t[1] for t in tracks})
                draw(frame, tracks, trails, count)
                writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if progress:
                    progress(count, total)
        if not count:
            raise ValueError("No frames found")
        seconds = time.perf_counter() - start
        record.update(status="completed", model=weights.name, model_version=version_of(weights), device=dev, frames=count,
                      seconds=round(seconds, 2), fps=round(count / seconds, 2),
                      latency_ms=round(1000 * infer_time / count, 1), tracked_boxes=boxes,
                      unique_tracks=len(seen), class_counts=dict(Counter(seen.values())),
                      output=str(out), **resource_usage(dev))
    except Exception as error:
        record["error"] = str(error)
        out.unlink(missing_ok=True)
        raise
    finally:
        append(record)
    return record
