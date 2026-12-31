"""LLM post-correction of lip-reading output (owner: Person B).

    correct(nbest: list[str], history: list[str], scores: list[float] | None = None) -> str

Lip reading confuses words that look alike on the lips (p/b/m, f/v, t/d/n...). Given the
engine's ranked n-best guesses and the recent conversation, an LLM picks the most likely
guess (or minimally repairs it) and returns it as a normal sentence.

Two limits keep the LLM from making things up: a guess the lip-reading model is sure of
(`scores`) is returned as is without asking the LLM, and an answer that does not look like
the guesses on the lips, or only adds words to the best one, is dropped.

Provider: Groq, model openai/gpt-oss-20b (fast/cheap production model; checked 2026-12-01,
the Llama 3.x models were retired 2026-08-16). Override with LLM_MODEL in .env.
If that model fails, LLM_FALLBACK_MODEL (openai/gpt-oss-120b) is tried once.
Key: LLM_API_KEY in the repo-root .env (or the environment).

Never breaks the pipeline: with no key, on any error, or after a 3 s deadline it returns
nbest[0] unchanged.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import functools
import logging
import math
import os
import re
from pathlib import Path
from typing import Protocol

API_KEY_ENV = "LLM_API_KEY"
MODEL_ENV = "LLM_MODEL"
FALLBACK_MODEL_ENV = "LLM_FALLBACK_MODEL"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-120b"
TIMEOUT_S = 3.0
MAX_HISTORY = 5
SURE_PROBABILITY = 0.7  # best guess vs the other guesses; from 30 clips of one speaker (2026-12)
MIN_SIMILARITY = 0.75  # 0-1, see lip_similarity()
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

        # No SDK retries: both models have to fit in the 3 s budget.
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


def get_providers() -> list[Provider]:
    """The main model, then the fallback. Empty without a key."""
    _load_dotenv()
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        return []
    main = os.environ.get(MODEL_ENV, "").strip() or DEFAULT_MODEL
    fallback = os.environ.get(FALLBACK_MODEL_ENV, "").strip() or DEFAULT_FALLBACK_MODEL
    return [_provider(key, model) for model in dict.fromkeys((main, fallback))]


def build_prompt(nbest: list[str], history: list[str]) -> str:
    recent = [h for h in history[-MAX_HISTORY:] if h.strip()]
    context = "\n".join(f"- {h}" for h in recent) if recent else "(no previous messages)"
    guesses = "\n".join(f"{i}. {g}" for i, g in enumerate(nbest, 1))
    return f"Recent conversation (oldest first):\n{context}\n\nLip-reading guesses (best first):\n{guesses}"


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


# Letters that look alike on the lips share a symbol; k, g and h are barely visible.
_LOOKS = str.maketrans({"b": "p", "m": "p", "v": "f", "d": "t", "n": "t", "l": "t", "z": "s",
                        "c": "s", "j": "s", "x": "s", "q": "w", "y": "i", "e": "i", "u": "o",
                        "k": None, "g": None, "h": None, "'": None})


def _lip_shape(text: str) -> str:
    return "".join(_words(text)).translate(_LOOKS)


def lip_similarity(sentence: str, nbest: list[str]) -> float:
    """0-1: how alike the sentence and its closest guess look (rough, based on spelling)."""
    shape = _lip_shape(sentence)
    return max(difflib.SequenceMatcher(None, shape, _lip_shape(g), autojunk=False).ratio() for g in nbest)


def _made_up(sentence: str, nbest: list[str]) -> bool:
    """True if the sentence was not on the lips: looks different, or is the best guess plus extra words."""
    words, best = _words(sentence), _words(nbest[0])
    if any(words == _words(g) for g in nbest):
        return False
    rest = iter(words)
    only_adds = len(words) > len(best) and all(w in rest for w in best)
    return only_adds or lip_similarity(sentence, nbest) < MIN_SIMILARITY


def is_sure(scores: list[float] | None) -> bool:
    """Is the best guess clearly ahead of the others? (softmax of the beam-search log scores)"""
    return bool(scores) and 1 / sum(math.exp(s - scores[0]) for s in scores) >= SURE_PROBABILITY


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


def _ask(providers: list[Provider], user: str) -> str:
    """First non-empty reply; models are tried in order."""
    for provider in providers:
        name = getattr(provider, "model", "?")
        try:
            reply = provider.complete(SYSTEM_PROMPT, user)
            if reply.strip():
                return reply
            log.warning("[correct] empty reply from %s", name)
        except Exception as exc:  # rate limit, network...: the next model may work
            log.warning("[correct] %s failed (%s: %s)", name, type(exc).__name__, str(exc)[:200])
    return ""


def _call_with_deadline(providers: list[Provider], user: str) -> str:
    """Hard 3 s wall-clock limit (the SDK timeout is per network phase, not total)."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(_ask, providers, user).result(timeout=TIMEOUT_S)
    finally:
        pool.shutdown(wait=False)  # don't block on a hung call; it dies with its timeout


def correct(nbest: list[str], history: list[str], scores: list[float] | None = None) -> str:
    nbest = [g for g in nbest if g and g.strip()]
    if not nbest:
        return ""
    if is_sure(scores):
        return nbest[0]
    providers = get_providers()
    if not providers:
        return nbest[0]
    try:
        reply = _call_with_deadline(providers, build_prompt(nbest, history))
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
    if _made_up(fixed, nbest):
        log.info("[correct] dropped %r: not what the lips showed", fixed)
        return nbest[0]
    return fixed


if __name__ == "__main__":
    import sys

    guesses = sys.argv[1:] or ["can i half some wader", "can i have some wader", "can i have some water"]
    print(correct(guesses, []))
