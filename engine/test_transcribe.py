"""Smoke test for engine.transcribe on the original (~15 fps) webcam clips.

Run from the repo root in the vocasight env (no PYTHONUTF8 needed):
    & "$HOME\\.venvs\\vocasight\\Scripts\\activate"
    python engine/test_transcribe.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from engine.transcribe import load_model, transcribe  # noqa: E402

CLIPS = [REPO_ROOT / "data" / "test" / f"test{i}.mp4" for i in (1, 2, 3)]


def main() -> int:
    t = time.perf_counter()
    load_model()
    print(f"model + LM load: {time.perf_counter() - t:.2f}s\n")

    failures = 0
    for clip in CLIPS:
        try:
            res = transcribe(clip)
        except Exception as exc:  # report every clip, then fail at the end
            failures += 1
            print(f"{clip.name}: FAILED {type(exc).__name__}: {exc}\n")
            continue
        assert set(res) == {"raw", "nbest", "scores", "time_taken"}, res
        assert res["nbest"] and res["nbest"][0] == res["raw"] and len(res["nbest"]) <= 5, res
        assert len(res["scores"]) == len(res["nbest"]), res
        print(f"{clip.name}  ({res['time_taken']:.2f}s)")
        print(f"  raw:   {res['raw']}")
        for i, hyp in enumerate(res["nbest"], 1):
            print(f"  {i}. {hyp}")
        print()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
