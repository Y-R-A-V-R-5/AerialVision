"""Feature engineering: scene and motion features from ground truth."""
import cv2
import numpy as np
import pandas as pd

from src.data.annotation_parser import list_frames, list_sequences, parse_annotations
from src.utils.config import log, resolve, save_json


def motion_features(ann: pd.DataFrame) -> pd.DataFrame:
    """Add box area and per-track speed (pixels per frame)."""
    df = ann.sort_values(["track_id", "frame"]).copy()
    df["area"] = df.w * df.h
    df["cx"], df["cy"] = df.x + df.w / 2, df.y + df.h / 2
    g = df.groupby("track_id")
    df["speed"] = np.hypot(g.cx.diff(), g.cy.diff()) / g.frame.diff()
    return df


def build_features(cfg: dict) -> None:
    """Training split only, so design choices never see val or test."""
    folder = resolve(cfg["root"]) / cfg["splits"]["train"]
    tables, sample_dir = [], resolve("data/samples")
    sample_dir.mkdir(parents=True, exist_ok=True)
    for seq in list_sequences(folder):
        ann = parse_annotations(folder / "annotations" / f"{seq}.txt")
        ann = ann[ann.category.isin(cfg["classes"])]
        tables.append(motion_features(ann).assign(sequence=seq))
        number, path = list_frames(folder / "sequences" / seq, cfg["image_extensions"])[0]
        img = cv2.imread(str(path))
        for r in ann[ann.frame == number].itertuples():
            cv2.rectangle(img, (r.x, r.y), (r.x + r.w, r.y + r.h), (0, 255, 0), 1)
            cv2.putText(img, str(r.track_id), (r.x, r.y), 0, 0.4, (0, 255, 0))
        cv2.imwrite(str(sample_dir / f"{seq}.jpg"), img)
    df = pd.concat(tables)
    out = resolve("data/interim")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "train_features.csv", index=False)
    save_json({"small_fraction_lt_32px": (df.area < 32**2).mean(),
               "median_objects_per_frame": df.groupby(["sequence", "frame"]).size().median(),
               "median_speed_px": df.speed.median()}, out / "feature_summary.json")
    log.info("Features written to %s", out)
