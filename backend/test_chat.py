"""Offline checks for POST /chat (no model, no network). From the repo root:
    python -m unittest backend.test_chat
"""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import groq
import httpx

from backend import chat as C

REQ = httpx.Request("POST", "http://test")


def ask(messages, key="k", **complete):
    mock = AsyncMock(**complete)
    with patch.object(C, "_load_dotenv"), patch.object(C, "_complete", mock), \
            patch.dict(os.environ, {"LLM_API_KEY": key}):
        res = asyncio.run(C.chat(C.ChatRequest(messages=messages)))
    if isinstance(res, dict):
        return 200, res, mock
    return res.status_code, json.loads(res.body)["error"]["code"], mock


def user(text="Hi"):
    return {"role": "user", "content": text}


class ChatTest(unittest.TestCase):
    def test_reply_and_context_limit(self):
        status, body, mock = ask([user(str(i)) for i in range(30)], return_value="Hello!")
        self.assertEqual((status, body), (200, {"reply": "Hello!"}))
        sent = mock.await_args.args[1]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual([m["content"] for m in sent[1:]], [str(i) for i in range(10, 30)])

    def test_errors(self):
        def status_error(cls, code):
            return cls("x", response=httpx.Response(code, request=REQ), body=None)

        for exc, expected in [
            (status_error(groq.RateLimitError, 429), (429, "ai_busy")),
            (status_error(groq.AuthenticationError, 401), (503, "ai_not_configured")),
            (groq.APITimeoutError(REQ), (504, "ai_timeout")),
            (groq.APIConnectionError(request=REQ), (502, "ai_failed")),
        ]:
            self.assertEqual(ask([user()], side_effect=exc)[:2], expected)
        self.assertEqual(ask([user()], return_value="")[:2], (502, "ai_failed"))
        self.assertEqual(ask([user()], key="")[:2], (503, "ai_not_configured"))
        self.assertEqual(ask([{"role": "assistant", "content": "Hi"}])[:2], (400, "bad_messages"))


if __name__ == "__main__":
    unittest.main()
