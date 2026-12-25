"""Tracking evaluation with py-motmetrics (not the official VisDrone toolkit)."""
import time

import motmetrics as mm
import numpy as np

from src.data.annotation_parser import list_frames, list_sequences, parse_annotations
from src.models.detector import best_weights
from src.models.tracker import track_sequence
from src.utils.config import device, log, resolve, save_json

METRICS = ["mota", "motp", "idf1", "num_switches", "num_false_positives", "num_misses",
           "mostly_tracked", "mostly_lost", "num_fragmentations"]


def in_ignored(box: list[float], regions: np.ndarray) -> bool:
    """True if the box centre lies inside any ignored region (x, y, w, h)."""
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return any(x <= cx <= x + w and y <= cy <= y + h for x, y, w, h in regions)


def evaluate_tracking(data_cfg: dict, model_cfg: dict, pipe: dict, split: str,
                      tag: str = "tracking") -> dict:
    folder = resolve(data_cfg["root"]) / data_cfg["splits"][split]
    weights, dev = best_weights(model_cfg), device(model_cfg["device"])
    ids = {name: cat for cat, name in data_cfg["classes"].items()}
    accs, names, frame_count, start = [], [], 0, time.perf_counter()
    for seq in list_sequences(folder):
        ann = parse_annotations(folder / "annotations" / f"{seq}.txt")
        frames = list_frames(folder / "sequences" / seq, data_cfg["image_extensions"])
        per_class = {c: mm.MOTAccumulator(auto_id=True) for c in pipe["eval_classes"]}
        for number, tracks in track_sequence(weights, frames, pipe, dev):
            frame_count += 1
            rows = ann[ann.frame == number]
            ignored = rows[rows.category == 0][["x", "y", "w", "h"]].to_numpy()
            for cls, acc in per_class.items():
                gt = rows[(rows.category == ids[cls]) & (rows.score != 0)]
                pred = [(t, b) for t, c, b, _ in tracks if c == cls and not in_ignored(b, ignored)]
                dist = mm.distances.iou_matrix(gt[["x", "y", "w", "h"]].to_numpy(),
                                               [b for _, b in pred], max_iou=1 - pipe["match_iou"])
                acc.update(gt.track_id.tolist(), [t for t, _ in pred], dist)
        accs += per_class.values()
        names += [f"{seq}/{c}" for c in per_class]
        log.info("Tracked %s", seq)
    elapsed = time.perf_counter() - start
    table = mm.metrics.create().compute_many(accs, names=names, metrics=METRICS, generate_overall=True)
    out = resolve(pipe["eval_dir"])
    table.to_csv(out / f"{tag}_{split}.csv")
    overall = table.loc["OVERALL"].replace({np.nan: None}).to_dict()
    save_json({"split": split, "overall": overall, "frames": frame_count, "seconds": elapsed,
               "fps_end_to_end": frame_count / elapsed,
               "note": "motp is mean IoU distance (lower is better)"}, out / f"{tag}_{split}.json")
    log.info("Overall: %s", overall)
    return {**overall, "fps": frame_count / elapsed}
