"""Transcribe a silent video of a speaker's lips into text using Auto-AVSR.

Public API (see docs/api.md):
    transcribe(video_path) -> {"raw": str, "nbest": [str, ...], "scores": [float, ...], "time_taken": float}

Runs the pretrained LRS3 visual-only model (LRS3_V_WER19.1) + English subword LM
from third_party/Visual_Speech_Recognition_for_Multiple_Languages, with the
MediaPipe face detector. If engine/usr2.py is set up, its guesses are combined with these. Needs the ~/.venvs/vocasight env (see engine/README.md).

The model is loaded lazily on the first transcribe() call and cached, so
importing this module is cheap and never fails, even without torch or weights.
Call load_model() at server startup to pay the ~5 s load up front.
"""

from __future__ import annotations

import builtins
import concurrent.futures
import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from configparser import ConfigParser
from fractions import Fraction
from pathlib import Path

from engine import usr2

REPO_ROOT = Path(__file__).resolve().parent.parent
VSR_REPO = REPO_ROOT / "third_party" / "Visual_Speech_Recognition_for_Multiple_Languages"
CONFIG_FILE = VSR_REPO / "configs" / "LRS3_V_WER19.1.ini"
MODEL_DIR = VSR_REPO / "benchmarks" / "LRS3" / "models" / "LRS3_V_WER19.1"
LM_DIR = VSR_REPO / "benchmarks" / "LRS3" / "language_models" / "lm_en_subword"

TARGET_FPS = 25
NBEST = 5
SEARCH_NBEST = 20  # guesses taken from each model before combining
# Share of the big model in the combined score. On 60 clips of two speakers 0.2-0.35 beat either
# model alone (one speaker: 8% of words wrong, against 11% and 18%).
BIG_MODEL_WEIGHT = 0.2
BIG_MODEL_ENV = "VSR_BIG_MODEL"  # set to 0 to use Auto-AVSR alone

log = logging.getLogger("uvicorn.error.vocasight.engine")

# Child processes (ffmpeg, any helper scripts) inherit UTF-8 mode. NOTE: this does
# not change open() in *this* interpreter (UTF-8 mode is fixed at startup); the
# token-file read is handled by _utf8_open below.
os.environ.setdefault("PYTHONUTF8", "1")


class FaceNotFoundError(Exception):
    """No face was detected in any frame of the clip."""


class ModelNotReadyError(NotImplementedError):
    """Weights, third_party repo or ML dependencies are missing.

    Subclasses NotImplementedError so backend/main.py maps it to 503 model_not_ready.
    """


def _utf8_open(file, mode="r", *args, **kwargs):
    """open() that defaults to UTF-8 for text mode (Windows defaults to cp1252)."""
    if "b" not in mode and "encoding" not in kwargs and len(args) < 2:
        kwargs["encoding"] = "utf-8"
    return builtins.open(file, mode, *args, **kwargs)


def _big_model_wanted() -> bool:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass
    return os.environ.get(BIG_MODEL_ENV, "1").strip() != "0"


def _spelling(text: str) -> str:
    """Lowercase, and join words the models write in two parts."""
    return re.sub(r"\bto (day|night|morrow)\b", r"to\1", text.lower())


def _best_scores(hyps: list[tuple[str, float]]) -> dict[str, float]:
    """Best score per distinct spelling."""
    out: dict[str, float] = {}
    for text, score in hyps:
        text = _spelling(text)
        if text:
            out[text] = max(score, out.get(text, float("-inf")))
    return out


def combine(main: list[tuple[str, float]], big: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Weighted average of the two models' log scores, best first.

    A guess missing from one list gets that list's lowest score.
    """
    a, b = _best_scores(main), _best_scores(big)
    if a and b:
        low_a, low_b, w = min(a.values()), min(b.values()), BIG_MODEL_WEIGHT
        a = {t: (1 - w) * a.get(t, low_a) + w * b.get(t, low_b) for t in {**a, **b}}
    return sorted((a or b).items(), key=lambda item: -item[1])


class _Engine:
    """Face detector + data loader + n-best AVSR model, built once."""

    def __init__(self) -> None:
        for path in (CONFIG_FILE, MODEL_DIR / "model.pth", LM_DIR / "model.pth"):
            if not path.is_file():
                raise ModelNotReadyError(f"Missing {path}. See engine/README.md (Setup, step 4).")
        try:
            import torch

            if str(VSR_REPO) not in sys.path:
                sys.path.insert(0, str(VSR_REPO))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pipelines.model as vsr_model
                from pipelines.data.data_module import AVSRDataLoader
                from pipelines.detectors.mediapipe.detector import LandmarksDetector
        except ImportError as exc:
            raise ModelNotReadyError(
                f"ML dependencies missing ({exc}). Run in the ~/.venvs/vocasight env (engine/README.md)."
            ) from exc

        # pipelines/model.py reads the subword token list with a bare open(); give that
        # module a UTF-8 open so it works without PYTHONUTF8 set before startup.
        vsr_model.open = _utf8_open
        from espnet.asr.asr_utils import parse_hypothesis

        class NBestAVSR(vsr_model.AVSR):
            """AVSR whose infer() returns the top-n hypotheses instead of only the best.

            BatchBeamSearch already returns every ended hypothesis sorted by score;
            the upstream infer() just keeps [:1].
            """

            def infer_nbest(self, data, n: int = SEARCH_NBEST) -> list[tuple[str, float]]:
                with torch.no_grad():
                    enc_feats = self.model.encode(data.to(self.device))
                    hyps = self.beam_search(enc_feats)
                out: list[tuple[str, float]] = []
                seen: set[str] = set()
                for h in hyps:  # best first
                    text, _, _, score = parse_hypothesis(h.asdict(), self.token_list)
                    text = " ".join(text.replace("▁", " ").replace("<eos>", "").split())
                    # different token sequences can spell the same words: keep the best one
                    if text and text not in seen:
                        seen.add(text)
                        out.append((text, score))
                    if len(out) == n:
                        break
                return out

        cfg = ConfigParser()
        cfg.read(CONFIG_FILE)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        speed_rate = cfg.getfloat("input", "v_fps") / cfg.getfloat("model", "v_fps")
        self.dataloader = AVSRDataLoader("video", speed_rate=speed_rate, detector="mediapipe")
        self.detector = LandmarksDetector()
        # Absolute paths (the .ini's paths are relative to VSR_REPO; never chdir in a server).
        self.model = NBestAVSR(
            "video",
            str(MODEL_DIR / "model.pth"),
            str(MODEL_DIR / "model.json"),
            str(LM_DIR / "model.pth"),
            str(LM_DIR / "model.json"),
            penalty=cfg.getfloat("decode", "penalty"),
            ctc_weight=cfg.getfloat("decode", "ctc_weight"),
            lm_weight=cfg.getfloat("decode", "lm_weight"),
            beam_size=cfg.getint("decode", "beam_size"),
            device=self.device,
        )

        self.big: usr2.BigModel | None = None
        if self.device.type == "cuda" and usr2.available() and _big_model_wanted():
            try:
                self.big = usr2.BigModel(self.device)
                log.info("USR 2.0 Huge loaded; combining both models")
            except Exception as exc:  # e.g. not enough GPU memory: Auto-AVSR works alone
                log.warning("USR 2.0 not loaded (%s: %s); using Auto-AVSR alone", type(exc).__name__, str(exc)[:300])
                torch.cuda.empty_cache()

    def run(self, clip: Path, name: str) -> list[tuple[str, float]]:
        """Guesses of both models combined, best first."""
        with warnings.catch_warnings(), concurrent.futures.ThreadPoolExecutor(1) as pool:
            warnings.simplefilter("ignore")  # torchvision read_video deprecation spam
            # Each model needs its own face alignment; both run on the CPU, so do them side by side.
            big_crops = pool.submit(self.big.crop, clip) if self.big else None
            try:
                landmarks = self.detector(str(clip))
            except AssertionError as exc:  # upstream: assert ..., "Cannot detect any frames in the video"
                raise FaceNotFoundError(f"No face detected in any frame of {name}") from exc
            data = self.dataloader.load_data(str(clip), landmarks)
            main = self.model.infer_nbest(data)
            big: list[tuple[str, float]] = []
            if big_crops:
                try:
                    crops = big_crops.result()
                    big = self.big.nbest(crops, SEARCH_NBEST) if crops is not None else []
                except Exception:
                    log.exception("USR 2.0 failed on %s; using Auto-AVSR alone", name)
        return combine(main, big)


_load_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load_model() -> _Engine:
    """Build the engine once; later calls return the cached instance."""
    return _Engine()


def load_model() -> None:
    """Load model + LM now (e.g. at server startup). Thread-safe, idempotent."""
    with _load_lock:
        _load_model()


def _fps(video: Path) -> Fraction | None:
    """Average frame rate via ffprobe, or None if it can't be read."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(video)],
        capture_output=True, text=True,
    )
    try:
        stream = json.loads(out.stdout)["streams"][0]
        rates = {Fraction(stream["avg_frame_rate"]), Fraction(stream["r_frame_rate"])}
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        return None
    return rates.pop() if len(rates) == 1 else min(rates)  # VFR webcam clips: both differ


def _to_25fps(src: Path, dst: Path) -> None:
    """Same conversion as backend/main.py: 25 fps H.264 mp4, no audio."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
           "-r", str(TARGET_FPS), "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise ValueError(f"ffmpeg could not convert {src.name}: {res.stderr.strip()[:300]}")


def transcribe(video_path: str | Path) -> dict:
    """Lip-read one clip showing one face.

    Returns {"raw": best text, "nbest": up to 5 distinct hypotheses (best first),
    "scores": their log scores (same order), "time_taken": seconds}. Text is lowercase without punctuation. time_taken covers
    fps conversion (if needed), face detection, cropping and decoding; it excludes the
    one-time model load.

    Raises FileNotFoundError, FaceNotFoundError, ModelNotReadyError (a
    NotImplementedError), or ValueError if ffmpeg can't convert the clip.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise ModelNotReadyError("ffmpeg/ffprobe not found on PATH")
    load_model()
    engine = _load_model()

    start = time.perf_counter()
    tmp_path: Path | None = None
    try:
        clip = video_path
        if _fps(video_path) != TARGET_FPS:
            fd, name = tempfile.mkstemp(suffix="_25fps.mp4")
            os.close(fd)
            tmp_path = Path(name)
            _to_25fps(video_path, tmp_path)
            clip = tmp_path
        hyps = engine.run(clip, video_path.name)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    hyps = hyps[:NBEST]
    nbest = [text for text, _ in hyps]
    scores = [round(float(score), 3) for _, score in hyps]
    return {
        "raw": nbest[0] if nbest else "",
        "nbest": nbest,
        "scores": scores,
        "time_taken": round(time.perf_counter() - start, 3),
    }
