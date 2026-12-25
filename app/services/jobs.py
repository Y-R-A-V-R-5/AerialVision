"""One background worker, so the GPU runs one video at a time."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from src.inference import pipeline
from src.inference.history import find_run
from src.utils.config import log

worker = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}


def process(job: str, source: Path, work: Path, name: str, overrides: dict) -> None:
    jobs[job] = {"status": "running", "done": 0, "total": 0}

    def progress(done: int, total: int) -> None:
        jobs[job] = {"status": "running", "done": done, "total": total}

    try:
        jobs[job] = pipeline.run_inference(source, job, name, overrides, progress)
    except Exception as error:
        log.exception("Job %s failed", job)
        jobs[job] = {"status": "failed", "error": str(error)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def submit(source: Path, work: Path, name: str, overrides: dict) -> str:
    job = uuid4().hex[:12]
    jobs[job] = {"status": "queued"}
    worker.submit(process, job, source, work, name, overrides)
    return job


def status(job: str) -> dict | None:
    return jobs.get(job) or find_run(job)
