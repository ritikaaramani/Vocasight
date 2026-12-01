# VocaSight

Webcam lip reading → text → speech. A person mouths a sentence to the webcam; VocaSight reads their
lips with a pretrained visual speech recognition model (Auto-AVSR), fixes the output with an LLM,
shows it in a chat and speaks it aloud. The other person can reply by voice ("Listen").

```
browser (React) ──video clip──► FastAPI /transcribe ──► ffmpeg 25 fps ──► engine.transcribe (Auto-AVSR)
      ▲                                                                         │
      └─ {raw, nbest, corrected, time_taken} ◄── eval.correct (LLM) ◄──────────┘
```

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

Use Chrome or Edge (needed for the Listen button's SpeechRecognition).

## Real backend

Follow [`engine/README.md`](engine/README.md) (Python 3.10, Auto-AVSR, models, ffmpeg), then:

```powershell
~/.venvs/vocasight/Scripts/python -m pip install -r backend/requirements.txt
cp .env.example .env              # optional: set LLM_API_KEY (Groq, gsk_...) for correction
.\run_backend.ps1                 # activates ~/.venvs/vocasight, loads the model once, serves :8000
```

## Evaluation

```bash
pip install -r eval/requirements.txt
python eval/record.py --speaker <name>
python eval/wer.py [--corrected]
```

## Branches

| Branch | Owner | For |
|--------|-------|-----|
| `feat/engine` | A | `engine/` (Auto-AVSR) |
| `feat/backend` | A | `backend/` (real endpoint) |
| `feat/eval` | B | `eval/` |
| `feat/frontend` | C | `frontend/` |

Experiment branches (`exp/...`) are created later from `main` when needed.
The old prototype is kept at tag `v1-prototype`.

See [`docs/workflow.md`](docs/workflow.md) for phases and rules.
