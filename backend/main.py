"""VocaSight API (real). Owner: Person A. Contract: docs/api.md

Must run in the ~/.venvs/vocasight env (Python 3.10, torch + Auto-AVSR deps, see
engine/README.md). From the repo root:
    .\\run_backend.ps1
or  uvicorn backend.main:app --port 8000
or  python backend/main.py

The model is loaded once at startup (lifespan), not per request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

import engine  # noqa: E402
from backend.chat import router as chat_router  # noqa: E402
from eval.correct import correct  # noqa: E402

TARGET_FPS = 25
MIN_CLIP_S = 0.5
MAX_CLIP_S = 15.0

# Child of uvicorn's logger so messages show up in the uvicorn console with its formatting.
log = logging.getLogger("uvicorn.error.vocasight")

# One GPU model: run one inference at a time (concurrent requests queue here).
_infer_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading lip-reading model (Auto-AVSR LRS3_V_WER19.1 + LM)...")
    start = time.perf_counter()
    try:
        await asyncio.to_thread(engine.load_model)
    except engine.ModelNotReadyError as exc:
        # Keep serving: /health works and /transcribe answers 503 model_not_ready
        # (each request retries the load).
        log.error("Model NOT loaded after %.1f s: %s", time.perf_counter() - start, exc)
    else:
        log.info("Model loaded in %.1f s", time.perf_counter() - start)
    yield


app = FastAPI(title="VocaSight API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)


class ClipError(Exception):
    """Upload could not be turned into a usable clip; carries the API error fields."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def error(status: int, code: str, message: str) -> JSONResponse:
    """Error format from docs/api.md."""
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def to_25fps_mp4(src: Path, dst: Path) -> None:
    """Re-encode any uploaded video (webm, mov, ...) to a 25 fps H.264 mp4 without audio."""
    if shutil.which("ffmpeg") is None:
        raise ClipError(503, "model_not_ready", "ffmpeg not found on PATH")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-r", str(TARGET_FPS), "-an", "-c:v", "libx264", "-crf", "12",  # default crf 23 blurs the lips
        "-pix_fmt", "yuv420p", str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
    if res.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise ClipError(422, "bad_video", f"Could not convert video: {res.stderr.strip()[:300]}")


def duration_s(clip: Path) -> float:
    """Duration of the converted mp4 (MediaRecorder webm often has no duration header)."""
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(clip)],
        capture_output=True, text=True, errors="ignore",
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        raise ClipError(422, "bad_video", "Could not read clip duration") from None


def prepare_clip(src: Path, dst: Path) -> float:
    """Convert to 25 fps mp4 and check its length. Returns the duration in seconds."""
    to_25fps_mp4(src, dst)
    dur = duration_s(dst)
    if not MIN_CLIP_S <= dur <= MAX_CLIP_S:
        raise ClipError(
            400, "bad_clip",
            f"Clip is {dur:.2f} s long; it must be between {MIN_CLIP_S} and {MAX_CLIP_S:g} s",
        )
    return dur


def run_engine(clip: Path) -> dict:
    with _infer_lock:
        return engine.transcribe(clip)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mock": False}


@app.post("/transcribe")
async def transcribe_endpoint(video: UploadFile = File(...), history: str | None = Form(None)):
    try:
        past = json.loads(history) if history else []
        if not isinstance(past, list) or not all(isinstance(s, str) for s in past):
            raise ValueError
    except ValueError:
        return error(400, "bad_history", "'history' must be a JSON array of strings")

    with tempfile.TemporaryDirectory(prefix="vocasight_") as tmp:
        src = Path(tmp) / f"upload{Path(video.filename or '').suffix or '.webm'}"
        with src.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        if src.stat().st_size == 0:
            return error(400, "empty_video", "Uploaded video is empty")

        clip = Path(tmp) / "clip_25fps.mp4"
        try:
            dur = await asyncio.to_thread(prepare_clip, src, clip)
        except ClipError as exc:
            return error(exc.status, exc.code, exc.message)

        try:
            result = await asyncio.to_thread(run_engine, clip)
        except engine.FaceNotFoundError as exc:
            return error(422, "no_face", f"{exc}. Face the camera and try again.")
        except engine.ModelNotReadyError as exc:
            return error(503, "model_not_ready", str(exc))
        except ValueError as exc:  # engine's own ffmpeg conversion failed
            return error(422, "bad_video", str(exc))
        except Exception as exc:  # keep the API's error shape for anything the model throws
            log.exception("transcribe failed")
            return error(500, "transcribe_failed", f"{type(exc).__name__}: {exc}")

    t0 = time.perf_counter()
    corrected = await asyncio.to_thread(correct, result["nbest"], past, result["scores"])
    log.info("clip %.2f s -> %r (engine %.2f s) -> %r (LLM %.2f s)", dur, result["raw"],
             result["time_taken"], corrected, time.perf_counter() - t0)
    return {
        "raw": result["raw"],
        "nbest": result["nbest"],
        "corrected": corrected,
        "time_taken": result["time_taken"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
