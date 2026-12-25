"""Convert VisDrone-MOT sequences to the YOLO detection layout."""
import shutil
from pathlib import Path

import cv2
import yaml

from src.data.annotation_parser import list_frames, list_sequences, parse_annotations
from src.data.validation import check_leakage
from src.utils.config import log, resolve


def yolo_line(cls: int, x: float, y: float, w: float, h: float, width: int, height: int) -> str | None:
    """Clip a pixel box to the image and normalise it; None if nothing remains."""
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, width), min(y + h, height)
    if x2 <= x1 or y2 <= y1:
        return None
    return (f"{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def prepare_dataset(cfg: dict) -> Path:
    """Export images and labels, preserving the official splits."""
    root, out = resolve(cfg["root"]), resolve(cfg["processed"])
    splits = {s: list_sequences(root / d) for s, d in cfg["splits"].items()}
    check_leakage(splits)
    index = {cat: i for i, cat in enumerate(cfg["classes"])}
    for split, folder in cfg["splits"].items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        for d in (img_dir, lbl_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        for seq in splits[split]:
            ann = parse_annotations(root / folder / "annotations" / f"{seq}.txt")
            by_frame = dict(tuple(ann.groupby("frame")))
            frames = list_frames(root / folder / "sequences" / seq, cfg["image_extensions"])
            for number, path in frames[:: cfg["frame_stride"][split]]:
                img = cv2.imread(str(path))
                if img is None:
                    raise ValueError(f"Unreadable image: {path}")
                height, width = img.shape[:2]
                lines, ignored = [], []
                rows = by_frame.get(number, ann.iloc[:0])
                for r in rows.itertuples():
                    if r.category == 0:
                        ignored.append((r.x, r.y, r.x + r.w, r.y + r.h))
                    elif r.category in index and r.score != 0:
                        line = yolo_line(index[r.category], r.x, r.y, r.w, r.h, width, height)
                        if line:
                            lines.append(line)
                name = f"{seq}_{number:07d}"
                target = img_dir / f"{name}{path.suffix.lower()}"
                if cfg["mask_ignored"] and ignored:
                    for x1, y1, x2, y2 in ignored:
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (114, 114, 114), -1)
                    cv2.imwrite(str(target), img)
                else:
                    shutil.copy2(path, target)
                (lbl_dir / f"{name}.txt").write_text("\n".join(lines))
        log.info("Prepared %s split", split)
    spec = {"path": str(out), **{s: f"images/{s}" for s in cfg["splits"]},
            "names": {i: cfg["classes"][c] for c, i in index.items()}}
    (out / "yolo.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    return out / "yolo.yaml"
