"""AerialVision web pages and JSON API:  uvicorn app.main:app"""
import base64
import hmac
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import config
from app.services import jobs, report
from src.inference.history import find_run, read_history
from src.utils.config import load_config, resolve

HERE = Path(__file__).parent
FRAME_TYPES = {".jpg", ".jpeg", ".png"}
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.globals["asset_version"] = max(f.stat().st_mtime_ns for f in (HERE / "static").iterdir())
app = FastAPI(title="AerialVision")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def authorised(request):
    """X-API-Key header (programs) or the key as the password in the browser prompt."""
    given = request.headers.get("x-api-key", "")
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            given = base64.b64decode(value).decode().partition(":")[2]
        except ValueError:
            return False
    return hmac.compare_digest(given.encode(), config.API_KEY.encode())


@app.middleware("http")
async def require_key(request: Request, call_next):
    if config.API_KEY and request.url.path != "/health" and not authorised(request):
        return Response("Unauthorised", 401, {"WWW-Authenticate": "Basic"})
    if request.method == "POST" and request.headers.get("sec-fetch-site") == "cross-site":
        return Response("Cross-site request refused", 403)
    return await call_next(request)


def page(request, name, **context):
    card = report.card()
    ready = (resolve(load_config("model")["production_dir"]) / "best.pt").is_file()
    return templates.TemplateResponse(request, name, {"card": card, "ready": ready, **context})


@app.get("/")
def home(request: Request):
    return page(request, "track.html", conf=load_config("pipeline")["conf"],
                tracker=load_config("pipeline")["tracker"],
                trackers=list(load_config("experiment")["trackers"]))


@app.get("/overview")
def overview(request: Request):
    return page(request, "overview.html", ds=report.dataset(),
                classes=load_config("data")["classes"])


@app.get("/dataset")
def dataset(request: Request):
    return page(request, "dataset.html", ds=report.dataset(), samples=report.samples())


@app.get("/architecture")
def architecture(request: Request):
    return page(request, "architecture.html", model=load_config("model"),
                pipe=load_config("pipeline"))


@app.get("/performance")
def performance(request: Request):
    return page(request, "performance.html", reports=report.evaluations(), plots=report.plots())


@app.get("/history")
def history(request: Request, page_no: int = Query(1, alias="page", ge=1)):
    runs = read_history()[::-1]
    start = (page_no - 1) * config.PAGE_SIZE
    return page(request, "history.html", rows=runs[start:start + config.PAGE_SIZE], total=len(runs),
                page_no=page_no, pages=max((len(runs) - 1) // config.PAGE_SIZE + 1, 1))


def found(run_id):
    row = find_run(run_id)
    if not row:
        raise HTTPException(404, "No such run")
    return row


@app.get("/history/{run_id}")
def run_page(request: Request, run_id: str):
    return page(request, "run.html", row=found(run_id))


def inside(folder: Path, name: str) -> FileResponse:
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/samples/{name}")
def sample(name: str):
    return inside(resolve("data/samples"), name)


@app.get("/plots/{name:path}")
def plot(name: str):
    if not name.endswith(".png"):
        raise HTTPException(404)
    return inside(resolve(load_config("pipeline")["eval_dir"]), name)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/v1/model/info")
def model_info():
    card = report.card()
    if not card:
        raise HTTPException(503, "No released model. Run: python -m src.main")
    return {k: card[k] for k in ("version", "sha256", "released", "classes", "total_params")}


@lru_cache(maxsize=1)
def detector():
    from src.models.detector import load_detector, serving_model
    from src.utils.config import device
    weights, dev = serving_model()
    return load_detector(weights), dev or device(load_config("model")["device"])


predict_lock = Lock()


@app.post("/api/v1/predict")
def predict(file: UploadFile = File(...), conf: float = Query(0.25, ge=0.01, le=1)):
    import cv2
    import numpy as np
    data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise HTTPException(400, "Not a readable image")
    try:
        with predict_lock:
            model, dev = detector()
            r = model.predict(image, conf=conf, imgsz=load_config("pipeline")["imgsz"],
                              device=dev, verbose=False)[0]
    except FileNotFoundError as error:
        raise HTTPException(503, str(error)) from error
    return [{"class": r.names[int(c)], "confidence": s, "xyxy": b} for b, s, c in
            zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]


def save_uploads(files: list[UploadFile], work: Path) -> tuple[Path, str]:
    """Stream uploads to disk with our own file names. Returns (source, display name)."""
    suffixes = [Path(f.filename or "").suffix.lower() for f in files]
    videos = config.CFG["video_extensions"]
    if len(files) == 1 and suffixes[0] in videos:
        targets = [work / f"input{suffixes[0]}"]
        source, name = targets[0], Path(files[0].filename).name
    elif all(s in FRAME_TYPES for s in suffixes):
        source = work / "frames"
        source.mkdir()
        from src.inference.pipeline import frame_number
        numbers = [frame_number(Path(f.filename)) for f in files]
        if len(set(numbers)) != len(numbers):
            raise ValueError("Duplicate frame numbers")
        targets = [source / f"{n:07d}{s}" for n, s in zip(numbers, suffixes)]
        name = f"{len(files)} frames"
    else:
        raise ValueError("Upload one MP4/AVI video, or JPG/PNG frames only")
    size = 0
    for upload, target in zip(files, targets):
        with target.open("wb") as out:
            while chunk := upload.file.read(1 << 20):
                size += len(chunk)
                if size > config.MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Upload too large")
                out.write(chunk)
    return source, name[:200]


@app.post("/api/v1/track", status_code=202)
def track(files: list[UploadFile] = File(...), conf: float | None = Form(None, ge=0.001, le=1),
          tracker: str | None = Form(None), track_buffer: int | None = Form(None, ge=1, le=600),
          match_thresh: float | None = Form(None, ge=0.1, le=1)):
    if tracker and tracker not in load_config("experiment")["trackers"]:
        raise HTTPException(400, "Unknown tracker")
    work = Path(tempfile.mkdtemp(dir=config.CFG["temp_dir"]))
    try:
        source, name = save_uploads(files, work)
    except (ValueError, HTTPException) as error:
        shutil.rmtree(work, ignore_errors=True)
        if isinstance(error, HTTPException):
            raise
        raise HTTPException(400, str(error)) from error
    overrides = {k: v for k, v in dict(conf=conf, tracker=tracker, track_buffer=track_buffer,
                                       match_thresh=match_thresh).items() if v is not None}
    return {"job_id": jobs.submit(source, work, name, overrides)}


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str):
    record = jobs.status(job_id)
    if not record:
        raise HTTPException(404, "Unknown job")
    return record


@app.get("/api/v1/results/{job_id}")
def results(job_id: str):
    record = job_status(job_id)
    if record["status"] != "completed":
        raise HTTPException(409, f"Job is {record['status']}")
    path = Path(record["output"])
    if not path.is_file():
        raise HTTPException(404, "Output video was removed")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}.mp4")


@app.get("/api/v1/history")
def api_history():
    return read_history()


@app.get("/api/v1/metrics")
def metrics():
    return report.evaluations()
