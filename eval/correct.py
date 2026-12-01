"""LLM post-correction of lip-reading output (owner: Person B).

    correct(nbest: list[str], history: list[str]) -> str

Lip reading confuses words that look alike on the lips (p/b/m, f/v, t/d/n...). Given the
engine's ranked n-best guesses and the recent conversation, an LLM picks the most likely
guess (or minimally repairs it) and returns it as a normal sentence.

Provider: Groq, model openai/gpt-oss-20b (fast/cheap production model; checked 2026-12-01,
the Llama 3.x models were retired 2026-08-16). Override with LLM_MODEL in .env.
Key: LLM_API_KEY in the repo-root .env (or the environment).

Never breaks the pipeline: with no key, on any error, or after a 3 s deadline it returns
nbest[0] unchanged.
"""

from __future__ import annotations

import concurrent.futures
import functools
import logging
import os
import re
from pathlib import Path
from typing import Protocol

API_KEY_ENV = "LLM_API_KEY"
MODEL_ENV = "LLM_MODEL"
DEFAULT_MODEL = "openai/gpt-oss-20b"
TIMEOUT_S = 3.0
MAX_HISTORY = 5
REPO_ROOT = Path(__file__).resolve().parent.parent

log = logging.getLogger("uvicorn.error.vocasight.correct")

SYSTEM_PROMPT = """\
You fix the output of a lip-reading model. You get the recent conversation and a ranked \
list of the model's guesses for one spoken sentence (best first). The guesses are \
lowercase, unpunctuated, and may contain errors between words that look the same on the \
lips: p/b/m, f/v, t/d/n, k/g, s/z, ch/j/sh, and similar.

Use the conversation to choose the guess the speaker most likely said. If no guess fits, \
minimally repair the best one by swapping look-alike sounds. Do not add new meaning, \
extra words, or commentary, and do not answer the speaker.

Reply with only that one sentence, in normal sentence case with punctuation."""


class Provider(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class GroqProvider:
    """Groq chat completions (OpenAI-compatible) via the official `groq` SDK."""

    def __init__(self, api_key: str, model: str):
        from groq import Groq  # lazy: the module imports fine without the SDK

        # No retries: one attempt has to fit in the 3 s budget.
        self._client = Groq(api_key=api_key, timeout=TIMEOUT_S, max_retries=0)
        self.model = model

    def complete(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            seed=0,
            max_completion_tokens=512,  # includes the (hidden) reasoning tokens
            reasoning_effort="low",     # gpt-oss is a reasoning model; keep it fast
            include_reasoning=False,
        )
        return resp.choices[0].message.content or ""


@functools.lru_cache(maxsize=1)
def _load_dotenv() -> None:
    """Read the repo-root .env once (does not override variables already set)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


@functools.lru_cache(maxsize=4)
def _provider(key: str, model: str) -> Provider:
    # Cached so the HTTP connection is reused across requests.
    return GroqProvider(key, model)


def get_provider() -> Provider | None:
    _load_dotenv()
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        return None
    return _provider(key, os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL)


def build_prompt(nbest: list[str], history: list[str]) -> str:
    recent = [h for h in history[-MAX_HISTORY:] if h.strip()]
    context = "\n".join(f"- {h}" for h in recent) if recent else "(no previous messages)"
    guesses = "\n".join(f"{i}. {g}" for i, g in enumerate(nbest, 1))
    return f"Recent conversation (oldest first):\n{context}\n\nLip-reading guesses (best first):\n{guesses}"


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def _clean(reply: str, nbest: list[str]) -> str | None:
    """Single-line sentence from the reply, or None if it doesn't look like a correction."""
    lines = [ln.strip() for ln in reply.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    text = lines[0].strip().strip('"').strip()
    text = re.sub(r"^\d+[.)]\s*", "", text)  # "2. I would like..." -> "I would like..."
    # Guard against the model answering/rambling instead of correcting.
    if len(_words(text)) > max(len(_words(g)) for g in nbest) + 2:
        return None
    return text or None


def _call_with_deadline(provider: Provider, user: str) -> str:
    """Hard 3 s wall-clock limit (the SDK timeout is per network phase, not total)."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(provider.complete, SYSTEM_PROMPT, user).result(timeout=TIMEOUT_S)
    finally:
        pool.shutdown(wait=False)  # don't block on a hung call; it dies with its timeout


def correct(nbest: list[str], history: list[str]) -> str:
    nbest = [g for g in nbest if g and g.strip()]
    if not nbest:
        return ""
    provider = get_provider()
    if provider is None:
        return nbest[0]
    try:
        reply = _call_with_deadline(provider, build_prompt(nbest, history))
    except concurrent.futures.TimeoutError:
        log.warning("[correct] LLM timed out after %.1f s; returning nbest[0]", TIMEOUT_S)
        return nbest[0]
    except Exception as exc:  # never break the pipeline on an LLM failure
        log.warning("[correct] LLM call failed (%s: %s); returning nbest[0]", type(exc).__name__, exc)
        return nbest[0]
    fixed = _clean(reply, nbest)
    if fixed is None:
        log.warning("[correct] unusable LLM reply %r; returning nbest[0]", reply[:200])
        return nbest[0]
    return fixed


if __name__ == "__main__":
    import sys

    guesses = sys.argv[1:] or ["can i half some wader", "can i have some wader", "can i have some water"]
    print(correct(guesses, []))
