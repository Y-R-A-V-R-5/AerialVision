"""VisDrone-MOT annotation parsing and sequence discovery."""
from pathlib import Path

import pandas as pd

COLUMNS = ["frame", "track_id", "x", "y", "w", "h", "score", "category", "truncation", "occlusion"]


def parse_annotations(path: Path) -> pd.DataFrame:
    """Load one sequence annotation file, keeping the original track IDs."""
    df = pd.read_csv(path, header=None, usecols=range(10))
    df.columns = COLUMNS
    return df.sort_values(["frame", "track_id"]).reset_index(drop=True)


def list_sequences(split_dir: Path) -> list[str]:
    seq_dir = split_dir / "sequences"
    if not seq_dir.is_dir():
        raise FileNotFoundError(f"Missing {seq_dir}. See README, 'Dataset'.")
    return sorted(p.name for p in seq_dir.iterdir() if p.is_dir())


def list_frames(seq_dir: Path, extensions: list[str]) -> list[tuple[int, Path]]:
    """Return (frame number, path) pairs in chronological order."""
    return sorted((int(p.stem), p) for p in seq_dir.iterdir() if p.suffix.lower() in extensions)
