# AerialVision

Detection, classification and multi-object tracking for drone video: **YOLO + ByteTrack on VisDrone-MOT**, served by **FastAPI + Uvicorn** with a web dashboard and a Sun/Moon theme switch.

**Contents:** [Problem](#1-problem-and-objectives) · [Architecture](#2-architecture) · [Structure](#3-project-structure) · [Installation](#4-installation) · [Dataset](#5-dataset) · [Pipeline](#6-pipeline-commands) · [Web app](#7-web-application) · [API](#8-api) · [Video inference](#9-video-inference) · [Configuration](#10-configuration) · [Outputs](#11-outputs) · [Metrics](#12-metrics) · [Tests](#13-tests) · [Docker](#14-docker) · [Hybrid](#15-optional-hybrid-deployment) · [Troubleshooting](#16-troubleshooting) · [Status and limitations](#17-verification-status-and-limitations)

---

## 1. Problem and objectives

Drone footage contains many small, crowded, moving objects. Detecting them frame by frame is not enough: analysis needs to know that a car in frame 100 is the same car as in frame 1.

Objectives:

- Detect and classify road users in aerial frames.
- Keep a persistent ID for each object across frames, and draw its trajectory.
- Measure detection, tracking and speed separately, with no invented numbers.
- Run fully on a local NVIDIA GPU, with a web UI, an API and a saved history.

## 2. Architecture

```mermaid
flowchart LR
  A[VisDrone-MOT] --> B[validate / analyze] --> C[prepare: YOLO format]
  C --> D[train YOLO] --> E[evaluate detection and tracking] --> F[release bundle]
  U[Browser / API client] --> G[FastAPI + Uvicorn] --> H[Job worker]
  H --> I[Inference pipeline: YOLO + ByteTrack]
  D --> I
  I --> J[Annotated MP4 + runs.jsonl]
  F --> G
```

The CLI and the web app call the same inference code (`src/inference/pipeline.py`).

| Area | Technology |
|---|---|
| Language | Python 3.10 or 3.11 |
| Detection / tracking | Ultralytics YOLO / ByteTrack (BoT-SORT for comparison) |
| Deep learning | PyTorch 2.5.1 (CUDA 12.1 build) |
| Image and data | OpenCV, NumPy, Pandas, Matplotlib |
| Web | FastAPI, Uvicorn, Jinja2, plain JavaScript |
| Tracking experiments | MLflow |
| Tracking metrics | py-motmetrics |

## 3. Project structure

```text
AerialVision/
├── app/                 web app (main.py, config.py, services/, templates/, static/)
├── src/                 model development and shared inference
│   ├── main.py          stage runner
│   ├── data/            parsing, validation, features, YOLO export
│   ├── models/          detector loading, tracker
│   ├── training/        fine-tuning with resume
│   ├── optimization/    tuning, compression
│   ├── evaluation/      detection, tracking, benchmark
│   ├── inference/       video/frame pipeline, run history
│   ├── release/         bundle for the web app
│   └── utils/           config, MLflow
├── configs/             data, model, pipeline, experiment, app (YAML)
├── data/                raw, interim, processed, samples
├── artifacts/           checkpoints, models, evaluations, predictions, history, release
├── tests/   notebooks/
├── main.py              same as python -m src.main
└── requirements.txt   Dockerfile   docker-compose.yml   .env.example
```

## 4. Installation

Run every command from the project root.

**Prerequisites:** Python 3.10 or 3.11, a recent NVIDIA driver (check with `nvidia-smi`), Git, and free disk space for the dataset and environment.

Use a **new** virtual environment. Do not install into another project's environment: these pins would replace its PyTorch.

**Windows (PowerShell)**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

**Linux / macOS**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

On macOS or a CPU-only machine, skip the `--index-url` line and remove `onnxruntime-gpu` from `src/requirements.txt`.

**Check the GPU**

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

`device: auto` in `configs/model.yaml` uses the GPU when available and falls back to CPU. Set `cpu` or `0` to force it.

RTX 50-series cards need a newer PyTorch build than 2.5.1. Change the two PyTorch pins (and Ultralytics if needed) before installing.

## 5. Dataset

[VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset), task 4 (multi-object tracking). Download the **train**, **val** and **test-dev** MOT archives from the links there and extract them to:

```text
data/raw/VisDrone-MOT/
├── VisDrone2019-MOT-train/     sequences/<name>/0000001.jpg ...   annotations/<name>.txt
├── VisDrone2019-MOT-val/       sequences/  annotations/
└── VisDrone2019-MOT-test-dev/  sequences/  annotations/
```

Annotation columns: `frame, target_id, left, top, width, height, score, category, truncation, occlusion`.

Classes used: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor. **Excluded:** category 0 (ignored region, greyed out in training images) and 11 (others). No categories are merged.

The official sequence-level splits are kept. There is no random frame splitting, and shared sequence names between splits stop the run.

## 6. Pipeline commands

**Everything in order** (validate → analyze → prepare → train → eval-det → eval-track → release):

```bash
python -m src.main
```

**Or one stage at a time:**

```bash
python -m src.main validate                      # integrity, leakage, manifest, class counts
python -m src.main analyze                       # features and ground-truth sample images
python -m src.main prepare                       # convert to YOLO layout
python -m src.main tune                          # optional short trials
python -m src.main train                         # fine-tune
python -m src.main train --resume                # continue an interrupted training
python -m src.main eval-det                      # validation detection metrics
python -m src.main eval-track                    # validation tracking metrics
python -m src.main compare-trackers              # ByteTrack vs BoT-SORT
python -m src.main compress benchmark            # FP16/INT8 variants, pick the fastest acceptable
python -m src.main eval-det eval-track --split test   # final test results, run last
python -m src.main release                       # publish model and reports to the web app
```

Notes:

- Unlike a cached build system, running a stage again **runs it again**. After an interruption, use `train --resume`, then the remaining stages.
- If `artifacts/evaluations/tuning.json` exists, training uses its best trial. Delete it to use `model.yaml`.
- After retraining, run the evaluations and `release` again. If you use compression, run `compress benchmark` again too, or delete `artifacts/models/production/selected.json`.
- Out of GPU memory: lower `train.batch` (then `train.imgsz`) in `configs/model.yaml`.

**MLflow:**

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --port 5000
```

## 7. Web application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. API documentation is at http://localhost:8000/docs. There is no separate frontend process. The app never starts training.

| Page | Shows |
|---|---|
| `/` | upload a video or frames, set confidence and tracker, watch progress |
| `/overview` | workflow, classes, model status, dataset totals |
| `/dataset` | splits, class distribution, samples with track IDs, sequences, issues |
| `/architecture` | detector layers, ByteTrack steps and settings, training configuration |
| `/performance` | detection and tracking metrics, benchmark, curves and confusion matrix |
| `/history`, `/history/<id>` | past runs, playback and download |

The Sun/Moon switch in the header changes the theme. It follows the system setting on first visit and remembers your choice.

Environment variables (set them in the shell; `.env` is read by Docker Compose only):

| Variable | Default | Purpose |
|---|---|---|
| `AERIAL_API_KEY` | empty | require a key (browser prompt: any user name, key as password) |
| `AERIAL_MODE` | `local` | `hybrid` refuses to start without a key |
| `AERIAL_MAX_UPLOAD_MB` | 500 | total upload limit |

```powershell
$env:AERIAL_API_KEY="choose-a-long-secret"     # PowerShell
```

```bash
export AERIAL_API_KEY="choose-a-long-secret"   # bash
```

## 8. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | health check |
| GET | `/api/v1/model/info` | released model details |
| POST | `/api/v1/predict` | detect objects in one image |
| POST | `/api/v1/track` | start a tracking job |
| GET | `/api/v1/jobs/{job_id}` | status and progress |
| GET | `/api/v1/results/{job_id}` | annotated MP4 |
| GET | `/api/v1/history` | all runs |
| GET | `/api/v1/metrics` | evaluation reports |

In PowerShell use `curl.exe`. Add `-H "X-API-Key: <key>"` when a key is set.

```bash
curl http://localhost:8000/health
curl -F "file=@frame.jpg" "http://localhost:8000/api/v1/predict?conf=0.25"
curl -F "files=@video.mp4" -F "conf=0.2" -F "tracker=bytetrack" http://localhost:8000/api/v1/track
curl http://localhost:8000/api/v1/jobs/JOB_ID
curl -o result.mp4 http://localhost:8000/api/v1/results/JOB_ID
```

Frames: repeat `-F "files=@0000001.jpg" -F "files=@0000002.jpg"`.

## 9. Video inference

```bash
python -m src.main infer --source path/to/video.mp4
python -m src.main infer --source data/raw/VisDrone-MOT/VisDrone2019-MOT-val/sequences/<name>
```

- Inputs: MP4, AVI (codec permitting), or numbered JPG/PNG frames.
- Frames are processed in numeric order. Missing or duplicate numbers and changing sizes are rejected.
- Video is read frame by frame, not loaded whole into memory.
- Output shows boxes, class, confidence, ID, trajectory, frame number and counts.
- Frame sequences use `default_fps` from `configs/app.yaml`. Audio is not kept.
- The browser accepts at most 1,000 files per upload. Use the command line for longer frame sequences.

## 10. Configuration

| File | Controls |
|---|---|
| `configs/data.yaml` | dataset root, splits, classes, frame stride, ignored-region masking |
| `configs/model.yaml` | weights, training settings, device, checkpoint and MLflow paths |
| `configs/pipeline.yaml` | confidence, IoU, image size, tracker thresholds, evaluation classes |
| `configs/experiment.yaml` | tuning trials, compression variants, benchmark, trackers |
| `configs/app.yaml` | title, host/port reference, upload limit, temp folder, output paths, mode |

Host and port are set on the `uvicorn` command line. The theme lives in `app/static/style.css`.

## 11. Outputs

| Path | Content |
|---|---|
| `data/processed/reports/` | manifest, issues, class counts and plots |
| `data/samples/` | ground-truth boxes with track IDs |
| `artifacts/checkpoints/` | best and last checkpoints |
| `artifacts/models/production/` | `best.pt`, metadata, training history, compressed variants |
| `artifacts/evaluations/` | detection, tracking and benchmark reports and plots |
| `artifacts/release/` | `model.pt`, `model_card.json` |
| `artifacts/predictions/` | annotated videos |
| `artifacts/inference_history/runs.jsonl` | one JSON record per run, append only |

Each record holds the run ID, time, input, source type, model and version, device, frames, duration, FPS, latency, tracked boxes, unique tracks, class counts, output path, status and error. CPU use and peak GPU memory are added when available.

## 12. Metrics

- **Detection:** precision, recall, F1, mAP@0.5, mAP@0.5:0.95, per class, confusion matrix, PR curves.
- **Tracking:** MOTA, MOTP (mean IoU distance, lower is better), IDF1, ID switches, false positives and negatives, mostly tracked/lost, fragmentation.
- **Speed:** latency (detect + track), end-to-end FPS, total time, frame count.

**No performance results are claimed for this project.** The pages show only what your own runs produce. Missing values say "Not evaluated" or "unavailable".

## 13. Tests

```bash
python -m pytest -q
```

## 14. Docker

Needs the NVIDIA Container Toolkit (on Windows: Docker Desktop with the WSL2 backend).

```bash
docker compose build
docker compose run --rm trainer validate analyze prepare train eval-det eval-track release
docker compose up api
```

The API is published on `127.0.0.1:8000` only.

## 15. Optional hybrid deployment

Local use never needs this. To reach your own machine from outside, use a [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/):

```powershell
$env:AERIAL_MODE="hybrid"
$env:AERIAL_API_KEY="choose-a-long-random-secret"
uvicorn app.main:app --host 127.0.0.1 --port 8000
# second terminal, after installing cloudflared
cloudflared tunnel --url http://localhost:8000
```

- The quick tunnel address is temporary and meant for testing. A stable address needs a named tunnel and a domain.
- Cloudflare's free plan limits each upload request (about 100 MB at the time of writing).
- Your computer must stay on. No cloud GPU is used.
- Never publish the key or put it in front-end code.
- The dashboard is served by FastAPI, so no Streamlit Community Cloud hosting is involved.

## 16. Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | update the driver; reinstall with the CUDA `--index-url` |
| `Missing .../sequences` | check the folder names in section 5 |
| `Run the prepare stage first` | `python -m src.main prepare` |
| `No trained model` | `python -m src.main train` |
| CUDA out of memory | lower `batch`, then `imgsz` |
| Data loader crashes on Windows | set `train.workers: 0` |
| Port already in use | `uvicorn app.main:app --port 8001` |
| "Release" shown as missing | `python -m src.main release` |
| Old look after editing files | restart the app and reload |

## 17. Verification status and limitations

**Tested** on a tiny synthetic dataset, on CPU, with Python 3.12, a newer PyTorch and Ultralytics 8.3.150: validate to release, tracker comparison, inference from video and frames, the web upload flow, the theme switch and the unit tests.

**Not tested:** real VisDrone data, GPU execution, the exact pinned environment (its versions resolve for Python 3.10), `tune`, `compress`, `benchmark`, `train --resume`, Docker and the tunnel.

Limitations:

- Tracking scores use py-motmetrics with a simple ignored-region filter, so they are not comparable with the official VisDrone leaderboard.
- Tracking is evaluated for car, van, truck, bus and pedestrian.
- "Tracked boxes" counts detections that received an ID, not every raw detection.
- The upload form has no model selector. It uses the benchmark-selected model, else `best.pt`.
- Progress is shown as a frame count, without a live frame preview.
- Job status is held in memory: queued jobs are lost on restart. Run a single Uvicorn worker.
- The server receives a whole upload before the size check. Use a reverse-proxy limit if exposed.
- Ultralytics is AGPL-3.0; check the licence before commercial use.

Future work: official VisDrone evaluation, tiled inference for very small objects, live preview and camera-motion compensation by default if the comparison supports it.
