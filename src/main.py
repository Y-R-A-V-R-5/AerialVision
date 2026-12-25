"""Pipeline stages.

python -m src.main                      all stages from validate to release
python -m src.main validate prepare     only these stages
"""
import argparse
from importlib import import_module
from pathlib import Path

from src.utils.config import load_config

DEFAULT = ["validate", "analyze", "prepare", "train", "eval-det", "eval-track", "release"]
EXTRA = ["tune", "compress", "benchmark", "compare-trackers", "infer"]


def fn(module: str, name: str):
    """Import lazily so light stages do not load the deep learning stack."""
    return getattr(import_module(f"src.{module}"), name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", metavar="stage", help=", ".join(DEFAULT + EXTRA))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--resume", action="store_true", help="continue interrupted training")
    parser.add_argument("--source", type=Path, help="video or frame folder for infer")
    a = parser.parse_args(argv)
    stages = a.stages or DEFAULT
    unknown = set(stages) - set(DEFAULT + EXTRA)
    if unknown:
        parser.error(f"unknown stage: {', '.join(sorted(unknown))}")
    if "infer" in stages and not a.source:
        parser.error("infer needs --source")
    d, m, p, e = (load_config(n) for n in ("data", "model", "pipeline", "experiment"))
    actions = {
        "validate": lambda: fn("data.validation", "validate_dataset")(d),
        "analyze": lambda: fn("data.features", "build_features")(d),
        "prepare": lambda: fn("data.preprocessing", "prepare_dataset")(d),
        "tune": lambda: fn("optimization.tuning", "tune")(d, m, e),
        "train": lambda: fn("training.train", "train_model")(d, m, a.resume),
        "eval-det": lambda: fn("evaluation.detection_metrics", "evaluate_detection")(d, m, p, a.split),
        "eval-track": lambda: fn("evaluation.tracking_metrics", "evaluate_tracking")(d, m, p, a.split),
        "compress": lambda: fn("optimization.compression", "compress")(d, m, p, e),
        "benchmark": lambda: fn("evaluation.benchmark", "benchmark")(d, m, p, e),
        "compare-trackers": lambda: fn("evaluation.benchmark", "compare_trackers")(d, m, p, e),
        "release": lambda: fn("release.publish", "release")(),
        "infer": lambda: print(fn("inference.pipeline", "run_inference")(a.source)),
    }
    for stage in stages:
        actions[stage]()


if __name__ == "__main__":
    main()
