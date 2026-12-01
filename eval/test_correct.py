"""Live test for eval.correct.correct() against the configured LLM (Groq).

Run from the repo root in the vocasight env:
    & "$HOME\\.venvs\\vocasight\\Scripts\\activate"
    python eval/test_correct.py

Needs LLM_API_KEY in the repo-root .env. A case passes when the output matches the
expected sentence (ignoring case/punctuation) AND is in sentence case with end punctuation.
Also checks the fallbacks (no key, bad key) return nbest[0] unchanged.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eval import correct as C  # noqa: E402

# (nbest best-first, history, expected)
CASES: list[tuple[list[str], list[str], str]] = [
    (["i would like a glass of wine", "i would like a glass of water"],
     ["You look thirsty"], "I would like a glass of water."),
    (["i would like a glass of water", "i would like a glass of wine"],
     ["Dinner is ready. We have red or white with the steak."], "I would like a glass of wine."),
    (["can i half some wader", "can i have some wader", "can i half some water"],
     [], "Can I have some water?"),
    (["see you tomorrow mourning", "see you tomorrow morning"],
     ["Have a good night!"], "See you tomorrow morning."),
    (["mass me the ben", "pass me the ben", "mass me the pen"],
     ["Can you sign this form for me?"], "Pass me the pen."),
    (["i drive a fan to work", "i drive a van to work"],
     ["How do you get to the office?"], "I drive a van to work."),
    (["how are you doing today", "how are you doing to day", "how are you doing"],
     [], "How are you doing today?"),
    (["can you call my mother please", "can you call my brother please"],
     ["I don't feel well."], "Can you call my mother please?"),
]


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split())


def well_formed(text: str) -> bool:
    return bool(text) and text[0].isupper() and text.rstrip()[-1] in ".?!"


def main() -> int:
    C._load_dotenv()
    if not os.environ.get(C.API_KEY_ENV, "").strip():
        print(f"No {C.API_KEY_ENV} set in {REPO_ROOT / '.env'}; cannot run live cases.")
        return 1
    model = os.environ.get(C.MODEL_ENV, "").strip() or C.DEFAULT_MODEL
    print(f"Provider: Groq, model: {model}, timeout {C.TIMEOUT_S} s\n")

    C.correct(["warm up"], [])  # first call pays TLS/connection setup; not counted
    failures, latencies = 0, []
    for i, (nbest, history, expected) in enumerate(CASES, 1):
        t0 = time.perf_counter()
        out = C.correct(nbest, history)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        ok = norm(out) == norm(expected) and well_formed(out)
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {i}. {dt:.2f}s  history={history}")
        print(f"      nbest    = {nbest}")
        print(f"      got      = {out!r}")
        if not ok:
            print(f"      expected = {expected!r}")
    print(f"\nLive cases: {len(CASES) - failures}/{len(CASES)} passed. "
          f"Latency avg {sum(latencies) / len(latencies):.2f}s, "
          f"min {min(latencies):.2f}s, max {max(latencies):.2f}s")

    # Fallbacks: must return nbest[0] unchanged and fast.
    real_key = os.environ[C.API_KEY_ENV]
    nb = ["i would like a glass of wine", "i would like a glass of water"]
    for label, key in (("no key", ""), ("invalid key", "gsk_invalid_key_for_test")):
        os.environ[C.API_KEY_ENV] = key
        t0 = time.perf_counter()
        out = C.correct(nb, ["You look thirsty"])
        dt = time.perf_counter() - t0
        ok = out == nb[0] and dt <= C.TIMEOUT_S + 0.5
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] fallback ({label}): {out!r} in {dt:.2f}s")
    os.environ[C.API_KEY_ENV] = real_key
    out = C.correct([], [])
    failures += out != ""
    print(f"[{'PASS' if out == '' else 'FAIL'}] empty nbest -> {out!r}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
