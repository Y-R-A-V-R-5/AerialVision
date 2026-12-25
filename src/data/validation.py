"""Integrity checks, leakage check, manifests and statistics."""
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.annotation_parser import (
    list_frames,
    list_sequences,
    parse_annotations,
)
from src.utils.config import log, resolve, save_json
from .dataset_manager import ensure_mot_dataset


VALID_SPLITS = ("train", "val", "test")


def check_leakage(splits: dict[str, list[str]]) -> None:
    """Raise an error if a sequence appears in more than one split."""
    names = list(splits)
    for i, split_a in enumerate(names):
        for split_b in names[i + 1:]:
            shared = set(splits[split_a]) & set(splits[split_b])
            if shared:
                raise ValueError(
                    f"Sequence leakage between {split_a} and {split_b}: "
                    f"{sorted(shared)}"
                )


def validate_dataset(cfg: dict) -> None:
    """Validate each split stored directly under the configured data root.

    Expected layout:
        <root>/
            train/sequences, train/annotations
            val/sequences,   val/annotations
            test/sequences,  test/annotations
    """
    root = resolve(cfg["root"])
    out = resolve(cfg["processed"]) / "reports"

    # The split names determine the directory names. Values in cfg["splits"]
    # are intentionally not used as folder names, preventing legacy names
    # such as VisDrone2019-MOT-test-dev from being appended to root.
    configured_splits = list(cfg["splits"].keys())
    invalid_splits = [s for s in configured_splits if s not in VALID_SPLITS]
    if invalid_splits:
        raise ValueError(
            f"Unsupported split(s): {invalid_splits}. "
            f"Use only {list(VALID_SPLITS)}."
        )

    # Download missing splits into root/train, root/val and root/test.
    ensure_mot_dataset(root, configured_splits)

    # Always read from the canonical split directories.
    split_sequences = {
        split: list_sequences(root / split)
        for split in configured_splits
    }
    check_leakage(split_sequences)

    manifest, issues, stats = [], [], {}

    for split in configured_splits:
        split_root = root / split
        counts: Counter = Counter()

        for seq in split_sequences[split]:
            sequence_dir = split_root / "sequences" / seq
            annotation_file = split_root / "annotations" / f"{seq}.txt"

            frames = list_frames(sequence_dir, cfg["image_extensions"])
            ann = parse_annotations(annotation_file)
            numbers = [number for number, _ in frames]

            if not numbers:
                issues.append(f"{seq}: no images")
                continue

            missing = sorted(
                set(range(numbers[0], numbers[-1] + 1)) - set(numbers)
            )
            if missing:
                issues.append(f"{seq}: {len(missing)} missing frames")

            shapes = set()
            for _, image_path in frames:
                image = cv2.imread(str(image_path))
                if image is None:
                    issues.append(f"{seq}: unreadable {image_path.name}")
                else:
                    shapes.add(image.shape[:2])

            if len(shapes) > 1:
                issues.append(f"{seq}: inconsistent frame sizes")

            checks = {
                "non-positive boxes": ((ann.w <= 0) | (ann.h <= 0)).sum(),
                "duplicate track IDs": ann[
                    ann.category.isin(cfg["classes"])
                ].duplicated(["frame", "track_id"]).sum(),
                "annotations without image": (~ann.frame.isin(numbers)).sum(),
            }
            issues.extend(
                f"{seq}: {value} {description}"
                for description, value in checks.items()
                if value
            )

            counts.update(ann.category.map(cfg["classes"]).dropna())
            manifest.append({
                "split": split,
                "sequence": seq,
                "frames": len(frames),
                "tracks": int(
                    ann[ann.category.isin(cfg["classes"])].track_id.nunique()
                ),
            })

        stats[split] = dict(counts)

    out.mkdir(parents=True, exist_ok=True)
    save_json(manifest, out / "manifest.json")
    save_json(issues, out / "issues.json")
    save_json(stats, out / "class_counts.json")

    for split, counts in stats.items():
        plt.figure(figsize=(9, 4))
        plt.bar(list(counts), list(counts.values()))
        plt.xticks(rotation=45, ha="right")
        plt.title(f"{split} box counts")
        plt.tight_layout()
        plt.savefig(out / f"classes_{split}.png")
        plt.close()

    log.info(
        "Validated %d sequences, %d issues. Reports: %s",
        len(manifest),
        len(issues),
        out,
    )
