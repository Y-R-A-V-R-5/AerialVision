"""Download and install VisDrone MOT splits into data/train, data/val and data/test."""
from pathlib import Path
import shutil
import zipfile

from huggingface_hub import hf_hub_download


REPO_ID = "vanthanh/VisDrone2019-MOT"

# Local split directory -> Hugging Face archive filename
DATASETS = {
    "train": "VisDrone2019-MOT-train.zip",
    "val": "VisDrone2019-MOT-val.zip",
    "test": "VisDrone2019-MOT-test-dev.zip",
}


def is_valid_dataset(dataset_dir: Path) -> bool:
    """Return True when a split contains both required MOT directories."""
    return (
        (dataset_dir / "sequences").is_dir()
        and (dataset_dir / "annotations").is_dir()
    )


def download_dataset(root: Path, split: str) -> None:
    """Download and install one split directly under root/<split>."""
    if split not in DATASETS:
        raise ValueError(
            f"Unknown split: {split}. Available splits: {list(DATASETS)}"
        )

    root = Path(root)
    destination = root / split
    staging = root / f".{split}_extracting"
    archive_name = DATASETS[split]

    # Do not download a split that is already installed correctly.
    if is_valid_dataset(destination):
        print(f"[DATASET] Already available: {destination}")
        return

    root.mkdir(parents=True, exist_ok=True)

    print(f"\n[DATASET] Downloading {split} from Hugging Face...")
    print(f"[DATASET] Archive: {archive_name}")

    try:
        archive = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=archive_name,
                repo_type="dataset",
            )
        )

        if not archive.is_file() or not zipfile.is_zipfile(archive):
            raise RuntimeError(f"Invalid or missing ZIP archive: {archive}")

        print(f"[DATASET] Download complete: {split}")
        print(f"[DATASET] Extracting {split}...")

        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)

        # Check every ZIP member before extraction (zip-slip protection).
        with zipfile.ZipFile(archive, "r") as zf:
            staging_resolved = staging.resolve()
            for member in zf.infolist():
                target = (staging / member.filename).resolve()
                if not target.is_relative_to(staging_resolved):
                    raise RuntimeError(f"Unsafe ZIP path: {member.filename}")
            zf.extractall(staging)

        # Archives may contain an enclosing directory. Find the directory
        # that directly contains both sequences/ and annotations/.
        dataset_root = None
        for sequence_dir in staging.rglob("sequences"):
            candidate = sequence_dir.parent
            if (candidate / "annotations").is_dir():
                dataset_root = candidate
                break

        if dataset_root is None:
            raise RuntimeError(
                f"Invalid {split} archive: expected sequences/ and annotations/."
            )

        print("[DATASET] Structure verified.")

        # Install into exactly root/<split>.
        # Remove an incomplete destination only after extraction is verified.
        if destination.exists():
            shutil.rmtree(destination)

        if dataset_root.resolve() == staging.resolve():
            staging.rename(destination)
        else:
            shutil.move(str(dataset_root), str(destination))
            shutil.rmtree(staging, ignore_errors=True)

        if not is_valid_dataset(destination):
            raise RuntimeError(f"Final verification failed for {destination}")

        print(f"[DATASET] Successfully installed: {destination}")

    except Exception as exc:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(
            f"Could not install VisDrone {split}: {exc}"
        ) from exc


def ensure_mot_dataset(root: Path, splits: list[str]) -> None:
    """Install only the requested splits under root/<split>."""
    root = Path(root)
    for split in splits:
        download_dataset(root, split)

    print(f"\n[DATASET] All requested splits are ready under: {root}")
