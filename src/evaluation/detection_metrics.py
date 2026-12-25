"""Detection evaluation (precision, recall, F1, mAP, confusion matrix)."""
from src.models.detector import best_weights, load_detector
from src.utils.config import device, log, resolve, save_json


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate_detection(data_cfg: dict, model_cfg: dict, pipe: dict, split: str) -> None:
    out = resolve(pipe["eval_dir"])
    model = load_detector(best_weights(model_cfg))
    m = model.val(data=str(resolve(data_cfg["processed"]) / "yolo.yaml"), split=split,
                  imgsz=pipe["imgsz"], batch=model_cfg["train"]["batch"],
                  device=device(model_cfg["device"]), plots=True,
                  project=str(out), name=f"detection_{split}", exist_ok=True)
    box = m.box
    report = {
        "split": split, "precision": box.mp, "recall": box.mr, "f1_of_means": f1(box.mp, box.mr),
        "mAP50": box.map50, "mAP50_95": box.map,
        "per_class": {m.names[c]: dict(zip(["precision", "recall", "mAP50", "mAP50_95"], box.class_result(i)))
                      for i, c in enumerate(box.ap_class_index)},
        "speed_ms_per_image": m.speed,
        "plots_dir": f"detection_{split}",
    }
    save_json(report, out / f"detection_{split}.json")
    log.info("mAP50=%.4f mAP50-95=%.4f", box.map50, box.map)
