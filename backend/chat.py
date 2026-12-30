"""POST /chat: talk to an AI. Contract: docs/api.md

Separate from lip reading: it takes finished text and returns a text reply. Uses the same
Groq key as eval/correct.py (LLM_API_KEY) but another model, so the two do not share a
rate limit. Override the model with CHAT_MODEL in the repo-root .env.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

DEFAULT_MODEL = "openai/gpt-oss-120b"
TIMEOUT_S = 20.0
MAX_CONTEXT = 20  # messages sent to the model per request

log = logging.getLogger("uvicorn.error.vocasight.chat")
router = APIRouter()

SYSTEM_PROMPT = """\
You are a friendly conversation partner inside VocaSight, an app that reads the user's lips \
and turns them into text. The user may not be able to use their voice.

Lip reading makes mistakes: words that look alike on the lips get swapped (pat/bat/mat, \
wader/water). If a message looks odd, work out what was probably meant and answer that. If \
you really cannot tell, ask one short question. Do not comment on their spelling or on lip \
reading unless they bring it up.

Keep replies to one to three short sentences unless the user asks for more. Write plain text \
without Markdown, lists or emoji."""


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)


@functools.lru_cache(maxsize=1)
def _load_dotenv() -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@functools.lru_cache(maxsize=1)
def _client(key: str):
    from groq import AsyncGroq

    return AsyncGroq(api_key=key, timeout=TIMEOUT_S, max_retries=0)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


async def _complete(key: str, messages: list[dict]) -> str:
    model = os.environ.get("CHAT_MODEL", "").strip() or DEFAULT_MODEL
    # The reasoning options only exist on gpt-oss models.
    extra = {"reasoning_effort": "low", "include_reasoning": False} if "gpt-oss" in model else {}
    resp = await _client(key).chat.completions.create(
        model=model, messages=messages, max_completion_tokens=1024, **extra
    )
    return (resp.choices[0].message.content or "").strip()


@router.post("/chat")
async def chat(req: ChatRequest):
    if req.messages[-1].role != "user":
        return _error(400, "bad_messages", "The last message must be from the user")
    try:
        import groq

        _load_dotenv()
    except ImportError as exc:
        return _error(503, "ai_not_configured", f"Missing Python package: {exc.name}")
    key = os.environ.get("LLM_API_KEY", "").strip()
    if not key:
        return _error(503, "ai_not_configured", "LLM_API_KEY is not set in .env")

    recent = [m.model_dump() for m in req.messages[-MAX_CONTEXT:]]
    try:
        reply = await _complete(key, [{"role": "system", "content": SYSTEM_PROMPT}, *recent])
    except groq.RateLimitError:
        return _error(429, "ai_busy", "The AI service's rate limit was reached")
    except groq.AuthenticationError:
        return _error(503, "ai_not_configured", "The AI service rejected LLM_API_KEY")
    except groq.APITimeoutError:
        return _error(504, "ai_timeout", "The AI service took too long to answer")
    except groq.APIError as exc:
        log.warning("chat failed: %s: %s", type(exc).__name__, exc)
        return _error(502, "ai_failed", f"The AI service returned an error ({type(exc).__name__})")
    if not reply:
        return _error(502, "ai_failed", "The AI service returned an empty reply")
    return {"reply": reply}
