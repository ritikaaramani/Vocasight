# VocaSight

Webcam lip reading → text. A person mouths a sentence to the webcam; VocaSight reads their
lips with a pretrained visual speech recognition model (Auto-AVSR), fixes the output with an LLM
and shows it in a chat. The other person can reply by voice ("Listen"), which is transcribed into
the same chat. The app never produces a voice itself.

```
browser (React) ──video clip──► FastAPI /transcribe ──► ffmpeg 25 fps ──► engine.transcribe (Auto-AVSR)
      ▲                                                                         │
      └─ {raw, nbest, corrected, time_taken} ◄── eval.correct (LLM) ◄──────────┘
```

## What the app does

- **Record / Stop**: records one sentence from the webcam (max 15 s, auto-stops) and sends it to the
  backend. The last 5 sentences go along as context for the LLM correction.
- **Result**: the corrected sentence, the raw lip-read text under it, model and total time, and
  **"Did you mean"** chips built from the model's top guesses (click one to replace the sentence).
- **Listen**: the other person speaks; the browser's speech recognition adds their words to the chat.
- **Talk with AI**: switch the conversation from Person to AI and lip-read (or typed) sentences are
  answered by an AI in the same panel. Needs `LLM_API_KEY`; the chat text is sent to Groq.
- **Status and errors**: a pill shows whether the model is online, the mock is running or the backend
  is offline; problems (no face found, clip too short or long, backend unreachable…) show a plain-language fix.

## Folders and owners

| Folder | Owner | What |
|--------|-------|------|
| `engine/` | A | Auto-AVSR wrapper: `transcribe(video_path)` |
| `backend/` | A | FastAPI: `main.py` (real), `mock_main.py` (fake, no ML) |
| `eval/` | B | `sentences.txt`, `record.py`, `wer.py`, `correct.py` |
| `frontend/` | C | Vite + React app |
| `docs/` | all | [`api.md`](docs/api.md) (contract), [`workflow.md`](docs/workflow.md) (team process) |
| `third_party/` | A | External repos (gitignored contents) |
| `legacy/` | — | Old frozen-ResNet + BiLSTM prototype (also at tag `v1-prototype`) |

`data/`, `models/` and `results/` are gitignored. Clips live on the shared Drive.

## Quick start (mock backend + frontend)

Requires Python 3.10+, Node 18+.

```bash
# 1. mock backend (terminal 1)
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install fastapi "uvicorn[standard]" python-multipart
python backend/mock_main.py       # http://localhost:8000

# 2. frontend (terminal 2)
cd frontend
cp .env.example .env              # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev                       # http://localhost:5173
```

Use Chrome or Edge (camera access, and SpeechRecognition for the Listen button). The mock returns
canned sentences, so the whole UI can be tried without a GPU or model files.

## Real backend

Not in git, set up once per machine: the Python 3.10 env, the VSR repo in `third_party/`, the
model weights (~1.1 GB) and ffmpeg. Follow [`engine/README.md`](engine/README.md) → Setup, then:

```powershell
~/.venvs/vocasight/Scripts/python -m pip install -r backend/requirements.txt
cp .env.example .env              # optional: set LLM_API_KEY (Groq, gsk_...) for correction
.\run_backend.ps1                 # Windows: activates ~/.venvs/vocasight, loads the model once, serves :8000
```

macOS/Linux: activate the env and run `python -m uvicorn backend.main:app --port 8000` from the repo root.

The frontend is the same as in the quick start; it talks to `http://localhost:8000` either way.
Without `LLM_API_KEY` the app still works and shows the model's best guess as a sentence.
A clip takes about 6 s on a laptop GPU (RTX 4050); CPU-only is much slower.

## Evaluation

```bash
pip install -r eval/requirements.txt
python eval/record.py --speaker <name>
python eval/wer.py [--corrected]
```

## Status

Working end to end on `main`: webcam → real Auto-AVSR backend → corrected sentence and chips in the
chat, Listen, and friendly errors.

Known issues:
- LLM correction (`eval/correct.py`, Groq `openai/gpt-oss-20b`) is unreliable:
  - It sometimes returns an empty reply, and the free tier rate-limits quickly (HTTP 429). In both
    cases it falls back to the model's best guess, so the user still gets a sentence.
  - It sometimes copies a sentence from the chat history instead of correcting the new clip. That
    wrong sentence is shown; the user can pick the right one from the "Did you mean" chips.
- `npm audit` reports vite/esbuild advisories for the dev server; fixing them needs a major Vite upgrade.

## Branches

| Branch | Owner | For |
|--------|-------|-----|
| `feat/engine` | A | `engine/` (Auto-AVSR) |
| `feat/backend` | A | `backend/` (real endpoint) |
| `feat/eval` | B | `eval/` |
| `feat/frontend` | C | `frontend/` |

All four are merged into `main`. Experiment branches (`exp/...`) are created later from `main` when needed.
The old prototype is kept at tag `v1-prototype`.

See [`docs/workflow.md`](docs/workflow.md) for phases and rules.
