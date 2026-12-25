"""FastAPI service: `uvicorn src.api.main:app`."""
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.inference.pipeline import read_history, run_inference
from src.models.detector import load_detector, serving_model
from src.utils.common import load_config, log, resolve

cfg = load_config("app")
worker = ThreadPoolExecutor(max_workers=1)  # one GPU job at a time
jobs: dict[str, dict] = {}
lock = Lock()


def auth(x_api_key: str = Header(default="")) -> None:
    """Enforced only when AERIAL_API_KEY is set."""
    key = os.getenv("AERIAL_API_KEY")
    if key and x_api_key != key:
        raise HTTPException(401, "Invalid API key")


app = FastAPI(title=cfg["title"], dependencies=[Depends(auth)])


@lru_cache(maxsize=1)
def detector():
    weights, dev = serving_model()
    return load_detector(weights), dev


def check_size(file: UploadFile) -> None:
    if file.size and file.size > cfg["max_upload_mb"] * 1e6:
        raise HTTPException(413, "File too large")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model/info")
def model_info():
    try:
        weights, dev = serving_model()
    except FileNotFoundError as error:
        raise HTTPException(503, str(error))
    return {"model": weights.name, "device": dev or "auto"}


@app.post("/predict")
def predict(file: UploadFile):
    check_size(file)
    image = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Not a readable image")
    with lock:
        model, dev = detector()
        result = model.predict(image, imgsz=load_config("pipeline")["imgsz"], device=dev, verbose=False)[0]
    return [{"class": result.names[int(c)], "confidence": s, "xyxy": b} for b, s, c in
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())]


def process(job: str, path: Path) -> None:
    jobs[job] = {"status": "running"}
    try:
        jobs[job] = run_inference(path, job)
    except Exception as error:
        log.exception("Job %s failed", job)
        jobs[job] = {"status": "failed", "error": str(error)}
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)


@app.post("/track", status_code=202)
def track(file: UploadFile):
    check_size(file)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in cfg["video_extensions"]:
        raise HTTPException(400, "Unsupported video type")
    job = uuid4().hex[:12]
    path = Path(tempfile.mkdtemp()) / f"input{suffix}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    jobs[job] = {"status": "queued"}
    worker.submit(process, job, path)
    return {"job_id": job}


def find(job_id: str) -> dict:
    record = jobs.get(job_id) or next((r for r in read_history() if r["run_id"] == job_id), None)
    if not record:
        raise HTTPException(404, "Unknown job")
    return record


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    return find(job_id)


@app.get("/results/{job_id}")
def results(job_id: str):
    record = find(job_id)
    if record["status"] != "completed":
        raise HTTPException(409, f"Job is {record['status']}")
    return FileResponse(record["output"], media_type="video/mp4")


@app.get("/history")
def history():
    return read_history()


@app.get("/metrics")
def metrics():
    folder = resolve(load_config("pipeline")["eval_dir"])
    return {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")}
