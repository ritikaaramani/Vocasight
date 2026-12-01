# API contract

Both `backend/mock_main.py` and `backend/main.py` implement this exactly. Base URL: `http://localhost:8000`.
**Any change to this file must be announced to the whole team before merging.**

## `POST /transcribe`

Request: `multipart/form-data`

| Field     | Type | Required | Notes |
|-----------|------|----------|-------|
| `video`   | file | yes      | One clip of the speaker's face (webm from MediaRecorder, mp4, mov…). The real backend converts it to a 25 fps mp4 with ffmpeg. |
| `history` | text | no       | JSON array of the last few corrected sentences, e.g. `["Hi there.", "How are you?"]`. Context for the LLM correction. Default `[]`. |

Response `200 application/json`:

```json
{
  "raw": "can i half some wader",
  "nbest": ["can i half some wader", "can i have some wader", "can i half some water", "can i have some water", "can i half the wader"],
  "corrected": "Can I have some water?",
  "time_taken": 1.84
}
```

| Field        | Type  | Meaning |
|--------------|-------|---------|
| `raw`        | str   | Lip-reading model output (lowercase, no punctuation). Always equals `nbest[0]`. |
| `nbest`      | str[] | Up to 5 distinct beam-search hypotheses, best first (same format as `raw`). Useful context for the LLM correction. |
| `corrected`  | str   | LLM's pick/minimal repair of `nbest` using `history`, in sentence case with punctuation. Equals `raw` if no `LLM_API_KEY` is set or the LLM fails or takes over 3 s. |
| `time_taken` | float | Seconds spent in `engine.transcribe` (model inference only). |

## Errors

Any non-2xx response has this body:

```json
{ "error": { "code": "bad_video", "message": "Could not convert video: ..." } }
```

| Status | `code`              | When |
|--------|---------------------|------|
| 400    | `empty_video`       | Uploaded file is empty. |
| 400    | `bad_history`       | `history` is not a JSON array of strings. |
| 400    | `bad_clip`          | Clip (after conversion to 25 fps) is shorter than 0.5 s or longer than 15 s. |
| 422    | `bad_video`         | ffmpeg could not read/convert the clip. |
| 422    | `no_face`           | No face detected in any frame of the clip (`engine.FaceNotFoundError`). Ask the user to face the camera and retry. |
| 500    | `transcribe_failed` | The model raised an error. |
| 503    | `model_not_ready`   | Engine not wired in yet / weights missing. |

FastAPI's own validation errors (e.g. missing `video` field) come back as 422 with FastAPI's default `{"detail": ...}` body.

## `GET /health`

`{"status": "ok", "mock": true|false}` — lets the frontend show which backend it is talking to.
