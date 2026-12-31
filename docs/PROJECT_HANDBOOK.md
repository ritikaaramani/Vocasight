# VocaSight — Complete Project Handbook

> **The single reference for the whole team.** It covers what VocaSight is, why it is built this way,
> every file in the repository, every library and version, every constant, the full life of a request
> from webcam to chat bubble, how to install and run each part, how to evaluate it, what went wrong in
> the first prototype, and every known issue.
>
> **Snapshot:** written 2026-12-08 against `main` at commit `e999566` ("docs: update README for the
> finished app"). Versions marked *"installed"* were read from the working development machine
> (`~/.venvs/vocasight`, Windows 11, RTX 4050 Laptop GPU). If the code changes, update this file in the same PR.
>
> **Related documents** (still the source of truth for their own topics):
> [`README.md`](../README.md) (short intro) · [`docs/api.md`](api.md) (API contract) ·
> [`docs/workflow.md`](workflow.md) (team process) · [`engine/README.md`](../engine/README.md) (model setup) ·
> [`legacy/ANALYSIS.md`](../legacy/ANALYSIS.md) (Generation 1 post-mortem) ·
> `docs/research_paper_notes.md` (paper material; untracked at the time of writing).

---

## Table of contents

1. [VocaSight in one minute](#1-vocasight-in-one-minute)
2. [Glossary](#2-glossary)
3. [The problem, the users and the interaction model](#3-the-problem-the-users-and-the-interaction-model)
4. [Repository map (every file)](#4-repository-map-every-file)
5. [Technology stack and every dependency](#5-technology-stack-and-every-dependency)
6. [System architecture](#6-system-architecture)
7. [Life of one request, step by step](#7-life-of-one-request-step-by-step)
8. [The engine (`engine/`) in depth](#8-the-engine-engine-in-depth)
9. [Inside the pretrained model (upstream Auto-AVSR)](#9-inside-the-pretrained-model-upstream-auto-avsr)
10. [The backend (`backend/`) in depth](#10-the-backend-backend-in-depth)
11. [API contract (full reference)](#11-api-contract-full-reference)
12. [LLM correction (`eval/correct.py`) in depth](#12-llm-correction-evalcorrectpy-in-depth)
13. [The frontend (`frontend/`) in depth](#13-the-frontend-frontend-in-depth)
14. [Visual design system](#14-visual-design-system)
15. [Evaluation tooling (`eval/`)](#15-evaluation-tooling-eval)
16. [Installation and running](#16-installation-and-running)
17. [Configuration and environment variables](#17-configuration-and-environment-variables)
18. [Errors: complete matrix and troubleshooting](#18-errors-complete-matrix-and-troubleshooting)
19. [Performance and resource numbers](#19-performance-and-resource-numbers)
20. [Generation 1: the legacy prototype](#20-generation-1-the-legacy-prototype)
21. [Team process, branches and history](#21-team-process-branches-and-history)
22. [Known issues, inconsistencies and gotchas](#22-known-issues-inconsistencies-and-gotchas)
23. [Security, privacy and licensing](#23-security-privacy-and-licensing)
24. [Future work](#24-future-work)
25. [FAQ](#25-faq)
26. [References](#26-references)
27. [Appendices: cheat sheets](#27-appendices-cheat-sheets)

---

## 1. VocaSight in one minute

**VocaSight turns lip movements into text.** A person mouths a sentence to an ordinary webcam. The
browser records the clip and sends it to a Python backend. The backend:

1. re-encodes the clip to 25 fps with **ffmpeg**,
2. runs a **pretrained visual speech recognition (VSR) model, Auto-AVSR** (`LRS3_V_WER19.1`), with a
   subword language model and beam search, and gets the **5 best guesses** ("n-best"),
3. asks an **LLM** (Groq, `openai/gpt-oss-20b`) to pick or minimally fix the most likely guess, using
   the last 5 chat messages as context,
4. returns `{raw, nbest, corrected, time_taken}`.

The browser shows the corrected sentence in a **chat**, the raw lip-read text under it, and
**"Did you mean" chips** built from the n-best list, so the user can fix a wrong guess with one click.
The other person replies by voice with the **Listen** button, which uses the browser's built-in speech
recognition. **The app never speaks**: text-to-speech was removed on purpose (commit `2693912`).

```
browser (React) ──video clip──► FastAPI /transcribe ──► ffmpeg 25 fps ──► engine.transcribe (Auto-AVSR)
      ▲                                                                         │
      └─ {raw, nbest, corrected, time_taken} ◄── eval.correct (LLM) ◄──────────┘
```

Key facts to remember:

| Fact | Value |
|---|---|
| Recognition model | Auto-AVSR visual-only, `LRS3_V_WER19.1` (≈1.0 GB) + `lm_en_subword` LM (≈215 MB) |
| Benchmark | 19.1 % WER on LRS3 (the number in the checkpoint name) |
| Fine-tuned on our data? | **No** — used zero-shot |
| Per-clip time (model loaded, RTX 4050 laptop) | ≈ 5.7 s for a 3.1 s clip; UI says "usually about 8 s" end-to-end |
| GPU memory | ≈ 1.2 GB |
| Clip length allowed | 0.5 – 15 s (frontend auto-stops at 14.5 s) |
| LLM budget | hard 3 s deadline, falls back to the best raw guess |
| Ports | backend `8000`, frontend dev server `5173` |
| Browsers | Chrome or Edge (MediaRecorder + Web Speech API) |

---

## 2. Glossary

| Term | Meaning in this project |
|---|---|
| **VSR** | Visual Speech Recognition, i.e. lip reading: video in, text out, no audio. |
| **AVSR** | Audio-Visual Speech Recognition. The upstream class is called `AVSR` even when used video-only. |
| **Auto-AVSR** | The model family we use (Ma et al., ICASSP 2023), trained partly on automatically transcribed data. |
| **LRS3** | *Lip Reading Sentences 3*, a dataset of TED/TEDx talk videos. Our model was trained and benchmarked on it. |
| **WER** | Word Error Rate = (substitutions + deletions + insertions) / words in the reference. Lower is better. 19.1 % ≈ 1 word in 5 wrong. |
| **CER** | Character Error Rate, same idea per character. |
| **Viseme** | A visible mouth shape. Several phonemes share one viseme: {p, b, m}, {f, v}, {t, d, n, s, z, k, g}, {sh, ch, j}. This is *why lip reading is ambiguous* and why we need context. |
| **n-best** | The top *n* (here 5) distinct sentences found by beam search, best first. `raw == nbest[0]`. |
| **Beam search** | Decoding that keeps the `beam_size` (40) most promising partial sentences at each step instead of only one. |
| **CTC** | Connectionist Temporal Classification, an alignment-free loss/scorer. Used here with weight 0.1 next to the attention decoder. |
| **Shallow fusion / LM weight** | Adding a separate language model's score (weight 0.3) during beam search so the output reads like real English. |
| **Subword / unigram5000** | The model's vocabulary: 5,047 SentencePiece unigram pieces (+ `<blank>` + `<eos>` = 5,049). `▁` marks the start of a word. |
| **Conformer** | Encoder block = Transformer self-attention + convolution module. The model's encoder is 12 Conformer layers. |
| **ROI** | Region of interest: the 96×96 (then 88×88) grayscale mouth crop the model actually sees. |
| **MediaPipe** | Google's on-device vision library; we use its BlazeFace *face detection* (6 keypoints, of which 4 are used). |
| **ffmpeg / ffprobe** | Command-line tools to convert video and read its properties. Must be on `PATH`. |
| **VFR** | Variable Frame Rate. Browser/webcam clips often are VFR, which the model can't use directly. |
| **Groq** | Hosted LLM inference provider with an OpenAI-compatible API. We call `openai/gpt-oss-20b` through it. |
| **Mock backend** | `backend/mock_main.py`: same API, canned answers, no ML. Lets the UI run without a GPU. |
| **Generation 1 / legacy** | The first prototype (frozen ResNet-18 + BiLSTM phrase classifier). Kept in `legacy/` and tag `v1-prototype`. |
| **Generation 2** | The current system (Auto-AVSR + LLM + chat UI). |
| **Person A / B / C** | Ownership roles: A = engine + backend, B = eval, C = frontend. |

---

## 3. The problem, the users and the interaction model

### 3.1 Who it is for

- People who can move their lips but cannot (or should not) use their voice: after a laryngectomy or
  tracheostomy, with vocal-cord paralysis, during recovery from intubation, or with other speech impairments.
- People in places where speaking aloud is impossible or unwanted (very noisy rooms, silence-required spaces).

### 3.2 How a conversation works

It is a **two-party chat**:

1. **User A (silent)** presses **Record**, mouths one short sentence, presses **Stop**.
   The sentence appears as a purple bubble on the right ("me").
2. **User B (hearing, speaking)** presses **Listen** and replies by voice. The browser's speech
   recogniser turns it into a white bubble on the left labelled **"Heard"** ("them").
3. Repeat. The last 5 messages (both sides) are sent with each new clip as context for the LLM.

### 3.3 Why it is hard

1. **Visemes ≠ phonemes**: "pat", "bat" and "mat" look the same. Only context can tell them apart.
2. **Speaker variation**: lip shape, beard, teeth, speaking style.
3. **Capture conditions**: cheap webcams, ~15 fps or variable frame rate, bad lighting, head angle, distance.
4. **Open vocabulary**: real conversation is not a fixed phrase list (this is what broke Generation 1, see §20).

### 3.4 Design principles that follow from this

- Use a **large pretrained sentence-level model** rather than training our own (we don't have the data).
- Keep **several guesses** (n-best) instead of one, and use **conversation context** to choose.
- **Never hide the uncertainty**: show the raw text and the alternatives; let the human fix it.
- **Never break the pipeline**: every optional step (LLM) falls back silently to something usable.
- **No synthetic voice**: the output is always visible, checkable text.

---

## 4. Repository map (every file)

```
vocasight/
├── .env.example            Template for the repo-root .env (LLM_API_KEY, LLM_MODEL, API_BASE_URL)
├── .gitignore              Ignores venvs, node_modules, .env*, data/, models/, results/, *.mp4, *.pth, *.pt, third_party/*/
├── README.md               Short project intro, quick start, status, known issues
├── run_backend.ps1         Windows launcher for the REAL backend (activates ~/.venvs/vocasight, starts uvicorn)
│
├── backend/                Owner: A
│   ├── __init__.py         Empty (makes `backend` a package so `backend.main:app` works)
│   ├── main.py             REAL FastAPI app: upload → ffmpeg → engine → LLM correction
│   ├── mock_main.py        MOCK FastAPI app: same contract, 4 canned answers cycled, no ML
│   └── requirements.txt    fastapi, uvicorn[standard], python-multipart, + -r ../eval/requirements.txt
│
├── engine/                 Owner: A
│   ├── __init__.py         Re-exports transcribe, load_model, FaceNotFoundError, ModelNotReadyError
│   ├── transcribe.py       The Auto-AVSR wrapper: model loading, fps normalisation, n-best decoding
│   ├── test_transcribe.py  Smoke test on data/test/test{1,2,3}.mp4
│   └── README.md           Full model setup guide, pins, downloads, measured timings
│
├── eval/                   Owner: B
│   ├── __init__.py         Empty (package marker; backend imports `eval.correct`)
│   ├── correct.py          LLM post-correction over the n-best list (Groq)
│   ├── test_correct.py     Live test of correct(): 8 cases + 3 fallback checks
│   ├── record.py           OpenCV recorder: one fixed-25-fps clip per sentence + transcripts.csv
│   ├── wer.py              Word error rate (raw and LLM-corrected) per speaker and overall
│   ├── sentences.txt       The 30 evaluation sentences
│   └── requirements.txt    opencv-python, jiwer, groq, python-dotenv
│
├── frontend/               Owner: C
│   ├── .env.example        VITE_API_BASE_URL=http://localhost:8000
│   ├── index.html          HTML shell: meta tags, inline SVG favicon, Google Fonts (Inter, Inter Tight)
│   ├── package.json        react, react-dom, lucide-react; dev: vite, @vitejs/plugin-react
│   ├── package-lock.json   Exact resolved versions
│   ├── vite.config.js      React plugin, dev server port 5173
│   └── src/
│       ├── main.jsx        React root, StrictMode, imports styles.css
│       ├── api.js          transcribeClip(), health(), ApiError, 60 s timeout
│       ├── App.jsx         The whole UI: camera, recording, chat, chips, Listen, status pill, errors
│       └── styles.css      "Light lavender glass" theme, layout, animations
│
├── docs/
│   ├── api.md              API contract (shared; announce changes to everyone)
│   ├── workflow.md         Ownership, phases, handoffs, rules
│   ├── PROJECT_HANDBOOK.md This file
│   └── research_paper_notes.md  (untracked) Material for the research paper
│
├── legacy/                 Generation 1 prototype, frozen (also git tag v1-prototype)
│   ├── README.md, ANALYSIS.md, requirements.txt, run_demo.bat, run_demo.sh
│   ├── configs/config.yaml
│   ├── src/{config,dataset,evaluate,infer,model,preprocess,record,train,tts}.py
│   ├── backend/main.py     FastAPI + WebSocket server
│   └── frontend/           React app with Live and Evaluation tabs (LiveView.jsx, EvalView.jsx, alarm.js…)
│
├── third_party/
│   ├── .gitkeep            The only tracked file here
│   └── Visual_Speech_Recognition_for_Multiple_Languages/   (cloned, gitignored; contains model weights)
│
└── data/                   (gitignored) local clips
    ├── test/test{1,2,3}.mp4 + *_25fps.mp4   original ~15 fps webcam clips + converted copies
    └── trial/me/{0,1}.mp4 + transcripts.csv  two trial recordings from eval/record.py
```

Not in git, by policy: `.env`, `data/`, `models/`, `results/`, any `*.mp4`, `*.pth`, `*.pt`, the cloned
`third_party/` repo, both virtual environments, `node_modules/`, `dist/`.

---

## 5. Technology stack and every dependency

### 5.1 Languages and runtimes

| Runtime | Version | Where | Why |
|---|---|---|---|
| Python | **3.10** (installed 3.10.21) | `~/.venvs/vocasight` — the real backend + engine + eval | MediaPipe 0.10.21 and the VSR repo don't support 3.13+. Upstream says 3.8, 3.10 works. |
| Python | 3.12 (installed 3.12.10) | repo-root `.venv` — mock backend and light tooling | Has **no torch**; the real engine raises `ModelNotReadyError` here. |
| Node.js | 18+ required (dev machine: v24.10.0, npm 11.6.1) | `frontend/` | Vite 5 needs Node 18+. |
| ffmpeg / ffprobe | any recent (dev machine: 9.0.1 "full_build" from gyan.dev) | system `PATH` | Video conversion and probing. Windows: `winget install Gyan.FFmpeg`. |
| CUDA | 12.6 wheels (`cu126`) | via PyTorch | GPU inference. CPU works but is much slower. |
| PowerShell | 5.1 | `run_backend.ps1` | Windows launcher. |

### 5.2 Python packages (real backend env `~/.venvs/vocasight`)

| Package | Pin / installed | Used by | Purpose / why pinned |
|---|---|---|---|
| `torch` | **2.7.1** (+cu126) | engine | Model inference. |
| `torchvision` | **0.22.1** | upstream VSR | `torchvision.io.read_video` decodes clips. **0.29 removed it** → `AttributeError`. |
| `torchaudio` | **2.7.1** | upstream | Imported by upstream transforms. |
| `mediapipe` | **0.10.21** | upstream detector | Uses `mp.solutions.face_detection`, **removed in ≥ 0.10.30 / 1.x**. Needs numpy < 2. |
| `opencv-python` | **4.11.0.86** | upstream crop, `eval/record.py` | 5.x needs numpy ≥ 2, which conflicts with mediapipe 0.10.21. |
| `numpy` | 1.26.4 (must be < 2) | everywhere | Forced by mediapipe. |
| `scikit-image` | 0.25.2 | upstream `video_process.py` | Similarity transforms (imported). |
| `sentencepiece` | 0.2.3 | upstream | Subword tokens. |
| `av` (PyAV) | 17.1.0 | torchvision video backend | Video decoding. |
| `hydra-core` / `omegaconf` | 1.3.8 / 2.3.1 | upstream `infer.py` | Only for the upstream CLI sanity check. |
| `scipy`, `six` | 1.15.3, 1.17.0 | upstream/espnet | Transitive. |
| `gdown` | 6.5.2 | setup only | Google Drive downloads of the weights (6.x has no `--fuzzy`; pass the file ID). |
| `fastapi` | ≥ 0.110 (tested 0.162.5) | backend | Web framework. |
| `uvicorn[standard]` | ≥ 0.29 (tested 0.54.0) | backend | ASGI server. |
| `python-multipart` | ≥ 0.0.9 (tested 0.0.32) | backend | Needed by FastAPI for `multipart/form-data` uploads. |
| `groq` | ≥ 1.0 (tested 1.7.0) | `eval/correct.py` | Official Groq SDK. Imported lazily. |
| `python-dotenv` | ≥ 1.0 (installed 1.2.4) | `eval/correct.py` | Reads the repo-root `.env`. Optional (skipped if missing). |
| `jiwer` | ≥ 3.0 | `eval/wer.py` | WER computation. **Not installed in the dev env at the time of writing** — run `pip install jiwer` before `wer.py` (see §22). |
| `espnet` (vendored) | inside the VSR repo | upstream | Model code, beam search, `parse_hypothesis`. Not a pip install. |

`backend/requirements.txt` includes `-r ../eval/requirements.txt`, so installing the backend requirements
also installs the eval ones (opencv, jiwer, groq, python-dotenv). Note that `opencv-python>=4.9` there
could upgrade the pinned 4.11 — re-run the pin from `engine/README.md` step 3c afterwards and check with `pip check`.

### 5.3 JavaScript packages (`frontend/`)

| Package | Declared | Resolved (lockfile) | Purpose |
|---|---|---|---|
| `react` | ^18.3.1 | 18.3.1 | UI library. |
| `react-dom` | ^18.3.1 | 18.3.1 | DOM renderer (`createRoot`). |
| `lucide-react` | 0.460.0 (exact) | 0.460.0 | Icon components (AudioLines, Mic, Square, Ear, ScanFace, Sun, …). |
| `vite` (dev) | ^5.4.11 | 5.4.21 | Dev server + bundler. |
| `@vitejs/plugin-react` (dev) | ^4.3.4 | 4.7.0 | JSX + Fast Refresh. |

No UI framework, no state library, no router, no CSS framework, no TypeScript. Fonts come from Google Fonts at runtime.

### 5.4 Browser APIs used

| API | Used for | Notes |
|---|---|---|
| `navigator.mediaDevices.getUserMedia` | Camera stream (video only, no audio) | Needs HTTPS or `localhost`. |
| `MediaRecorder` | Recording the clip as webm (vp9/vp8) or mp4 | `isTypeSupported` picks the codec. |
| `SpeechRecognition` / `webkitSpeechRecognition` | **Listen** button | Chrome/Edge; sends audio to the browser vendor's cloud service; needs internet. |
| `fetch`, `FormData`, `AbortController`, `AbortSignal.timeout` | Talking to the backend | 60 s timeout for `/transcribe`, 3 s for `/health`. |
| `performance.now()` | Timers (recording length, total time) | |

### 5.5 External services

| Service | Used for | Required? |
|---|---|---|
| Groq API (`openai/gpt-oss-20b`) | LLM correction | Optional. Without `LLM_API_KEY` the app still works (raw best guess). Free tier rate-limits quickly (HTTP 429). |
| Google Fonts | Inter / Inter Tight | Optional (falls back to system fonts). |
| Browser speech service | Listen | Only for Listen. |
| Google Drive | One-time model download; shared team storage for recorded clips | Setup only. |
| GitHub `ritikaaramani/Vocasight` | Repository (remote `origin`) | — |

---

## 6. System architecture

### 6.1 Component diagram

```
┌──────────────────────────── Browser (Chrome/Edge) ─────────────────────────────┐
│ frontend/src/App.jsx                                                           │
│  getUserMedia 640×480 @ ideal 30 fps (no audio) ──► <video> preview (mirrored)│
│  MediaRecorder (vp9→vp8→webm→mp4) ──► Blob                                     │
│  api.js transcribeClip(blob, last 5 messages) ─────────────┐                   │
│  api.js health() every 10 s ──────────────┐                │                   │
│  SpeechRecognition (en-US) ──► "Heard" bubbles             │                   │
└───────────────────────────────────────────┼────────────────┼───────────────────┘
                                 GET /health│                │POST /transcribe (multipart)
┌───────────────────────────────────────────▼────────────────▼───────────────────┐
│ backend/main.py  (FastAPI on uvicorn, 127.0.0.1:8000, ~/.venvs/vocasight, Py 3.10)
│  lifespan: engine.load_model() once at startup (≈5–10 s)                       │
│  /transcribe:                                                                  │
│   1. validate history JSON                                                     │
│   2. save upload to temp dir  ──► 3. ffmpeg → 25 fps H.264 mp4, no audio       │
│   4. ffprobe duration ∈ [0.5, 15] s                                            │
│   5. engine.transcribe(clip) under a threading.Lock (one GPU model)            │
│   6. eval.correct.correct(nbest, history) (≤ 3 s, never fails)                 │
│   7. JSON {raw, nbest, corrected, time_taken}                                  │
└───────────┬───────────────────────────────────────────────┬────────────────────┘
            │                                               │ HTTPS
┌───────────▼────────────── engine/transcribe.py ───┐  ┌────▼─────────────────────┐
│ MediaPipe face detection (4 keypoints / frame)    │  │ Groq chat completions    │
│ landmark interpolation + smoothing + affine align │  │ openai/gpt-oss-20b       │
│ 96×96 gray mouth crop → center 88×88 → normalise  │  │ temperature 0, seed 0    │
│ Conv3D+ResNet-18 → 12× Conformer → 6× Transformer │  └──────────────────────────┘
│ decoder; beam 40 + CTC 0.1 + LM 0.3 → 5-best      │
│ (code from third_party/VSR repo, unmodified)      │
└───────────────────────────────────────────────────┘
```

### 6.2 Two Python environments (important!)

| Env | Python | Contains | Can run |
|---|---|---|---|
| `.venv` in the repo root | 3.12 | fastapi, uvicorn, python-multipart (and whatever you add) | `backend/mock_main.py` only |
| `~/.venvs/vocasight` (outside the repo) | 3.10 | everything in §5.2 incl. torch + CUDA | `backend/main.py`, `engine/*`, `eval/*` |

Keep them separate: torch + mediapipe pins would break a general-purpose env, and the repo-root `.venv`
is gitignored and small.

### 6.3 Mock vs real backend

Both serve the **same URL** (`http://localhost:8000`) and the **same contract**. The frontend learns which
one it is talking to from `GET /health` (`"mock": true|false`) and shows it in the status pill. This is
how the frontend was built in parallel with the ML work (Phase 0/1 of the workflow).

---

## 7. Life of one request, step by step

Follow one sentence, "can i have some water", from the user's mouth to the chat.

| # | Where | What happens | Code |
|---|---|---|---|
| 1 | Browser | On page load the camera opens at ideal 640×480, 30 fps, **no audio**. The `<video>` preview is mirrored with CSS only; the recorded stream is **not** mirrored. | `App.jsx` camera effect, `styles.css .camera video` |
| 2 | Browser | Every 10 s `GET /health` updates the pill: *Connecting… / Lip-reading model online / Mock backend / Backend offline*. | `App.jsx` status effect, `api.js health()` |
| 3 | Browser | User presses **Record**. `pickMimeType()` chooses the first supported of `video/webm;codecs=vp9`, `video/webm;codecs=vp8`, `video/webm`, `video/mp4`. A `MediaRecorder` starts; phase → `recording`. | `startRecording()` |
| 4 | Browser | A 100 ms timer updates the "REC 0:03.2 / 0:15.0" badge and progress bar; at **14.5 s** it auto-stops. | timer effect |
| 5 | Browser | User presses **Stop** → phase `reading`, `rec.stop()`. In `onstop`, chunks become one Blob. If the recording lasted **< 0.5 s** it is rejected locally ("That was too short"). | `stopRecording()`, `rec.onstop` |
| 6 | Browser | `transcribeClip(blob, history())`: `FormData` with `video` = `clip.webm` (or `.mp4`) and `history` = JSON of the **last 5 chat messages' text** (both parties, including chip edits). 60 s `AbortController` timeout. | `api.js` |
| 7 | Backend | `history` parsed with `json.loads`; must be a list of strings, else **400 `bad_history`**. | `transcribe_endpoint` |
| 8 | Backend | A temp dir `vocasight_*` is created. The upload is streamed to `upload.webm` (suffix from the filename, default `.webm`). Size 0 → **400 `empty_video`**. | |
| 9 | Backend (thread) | `ffmpeg -y -loglevel error -i upload.webm -r 25 -an -c:v libx264 -pix_fmt yuv420p clip_25fps.mp4`. Failure or empty output → **422 `bad_video`**. No ffmpeg → **503 `model_not_ready`**. | `to_25fps_mp4()` |
| 10 | Backend (thread) | `ffprobe … format=duration` on the converted mp4 (MediaRecorder webm often has no duration header, which is why it is measured *after* conversion). Outside **[0.5, 15.0] s** → **400 `bad_clip`**. | `duration_s()`, `prepare_clip()` |
| 11 | Backend (thread) | `run_engine()` takes the global `_infer_lock` (one request on the GPU at a time; others wait) and calls `engine.transcribe(clip)`. | |
| 12 | Engine | Checks the file exists and ffmpeg/ffprobe are on PATH; ensures the model is loaded; starts the timer. `ffprobe` reads the frame rate; the backend's file is already 25 fps, so **no second conversion**. | `transcribe()`, `_fps()` |
| 13 | Upstream | MediaPipe face detection on every frame (full-range model first, short-range if no face anywhere). No face in any frame → `AssertionError` → `FaceNotFoundError` → **422 `no_face`**. | `LandmarksDetector` |
| 14 | Upstream | Missing landmarks are interpolated; landmarks are smoothed over a ±6-frame window; each frame is converted to gray and affine-aligned to a mean face (256×256); a 96×96 mouth patch is cut. | `VideoProcess` |
| 15 | Upstream | Tensor → /255 → center crop 88×88 → normalise (mean 0.421, std 0.165). | `VideoTransform` |
| 16 | Engine | `NBestAVSR.infer_nbest`: encoder forward pass, batch beam search (beam 40, decoder 0.9 / CTC 0.1 / LM 0.3), walk the sorted hypotheses, convert tokens to text, drop duplicates, keep 5. | `_Engine.run()` |
| 17 | Engine | Lowercase; returns `{"raw": nbest[0], "nbest": [...], "time_taken": s}`. Temp file (if any) deleted. | |
| 18 | Backend | Temp dir (upload + converted clip) is deleted — **no video is kept**. | `with TemporaryDirectory` |
| 19 | Backend (thread) | `correct(nbest, history)` → Groq call with a 3 s hard deadline. Any problem → `nbest[0]`. | `eval/correct.py` |
| 20 | Backend | Logs `clip 3.10 s -> 'can i half some wader' (engine 5.70 s) -> 'Can I have some water?' (LLM 0.80 s)` and returns 200 JSON. | |
| 21 | Browser | If `corrected === raw` (LLM skipped/failed) the frontend makes it a sentence itself (`toSentence`: capitalise, "i"→"I", add "?" for question words else "."). A "me" message is appended with `text`, `corrected`, `raw`, `nbest`, `modelTime`, `totalTime`. | `send()` |
| 22 | Browser | The bubble shows the sentence (26 px bold), `lip-read: "…"`, the **Did you mean** chips and `model X s · total Y s`. Clicking a chip replaces `text` (and therefore the history sent next time). | `MyMessage` |
| 23 | Browser | Any error → a dismissible red card with a plain-language title, a fix, and the technical detail in small print. | `friendlyError()` |

---

## 8. The engine (`engine/`) in depth

### 8.1 Public API

```python
import engine
engine.load_model()                       # optional: pay the ≈5–10 s load now (idempotent, thread-safe)
engine.transcribe("clip.mp4")             # -> {"raw": str, "nbest": [str, ...], "time_taken": float}
engine.FaceNotFoundError                  # no face in any frame
engine.ModelNotReadyError                 # subclass of NotImplementedError: weights/deps/ffmpeg missing
```

Importing `engine` is cheap and **never imports torch** — the heavy imports happen inside `_Engine.__init__`.
That is why the backend module can import `engine` even in an env without torch, and why the error only
appears (as a clean 503) when a request actually needs the model.

### 8.2 Constants (`engine/transcribe.py`)

| Name | Value | Meaning |
|---|---|---|
| `REPO_ROOT` | parent of `engine/` | Used to build absolute paths. |
| `VSR_REPO` | `third_party/Visual_Speech_Recognition_for_Multiple_Languages` | Upstream checkout. |
| `CONFIG_FILE` | `VSR_REPO/configs/LRS3_V_WER19.1.ini` | Decode settings (§9.4). |
| `MODEL_DIR` | `VSR_REPO/benchmarks/LRS3/models/LRS3_V_WER19.1` | `model.pth` (≈1.0 GB) + `model.json`. |
| `LM_DIR` | `VSR_REPO/benchmarks/LRS3/language_models/lm_en_subword` | `model.pth` (≈215 MB) + `model.json`. |
| `TARGET_FPS` | 25 | The model's frame rate. |
| `NBEST` | 5 | Distinct hypotheses returned. |

At import it also sets `os.environ.setdefault("PYTHONUTF8", "1")` so **child processes** run in UTF-8 mode.
This does *not* change `open()` in the running interpreter (UTF-8 mode is fixed at startup) — that is what
`_utf8_open` is for.

### 8.3 Exceptions

- `FaceNotFoundError(Exception)` — raised when upstream asserts "Cannot detect any frames in the video".
- `ModelNotReadyError(NotImplementedError)` — raised when: a weight/config file is missing, an ML import
  fails, or ffmpeg/ffprobe are not on PATH. It subclasses `NotImplementedError` deliberately so the
  backend's original "not wired yet → 503" mapping still applies.
- `ValueError` — the engine's own ffmpeg conversion failed (backend → 422 `bad_video`).
- `FileNotFoundError` — the path doesn't exist.

### 8.4 `_utf8_open` — the Windows encoding fix

Upstream `pipelines/model.py` reads `tokens/unigram5000_units.txt` with a bare `open(path)`. On Windows
that uses cp1252 and crashes with `UnicodeDecodeError` on the `▁` characters. Instead of requiring
everyone to set `PYTHONUTF8=1` **before** Python starts, the engine replaces the `open` name **inside that
module only** (`vsr_model.open = _utf8_open`). `_utf8_open` adds `encoding="utf-8"` for text-mode opens
when no encoding was given. `third_party/` stays unmodified.

### 8.5 `_Engine` — built once

`__init__` does, in order:

1. Checks `CONFIG_FILE`, `MODEL_DIR/model.pth`, `LM_DIR/model.pth` exist → otherwise `ModelNotReadyError`
   pointing to engine/README step 4.
2. Imports torch, puts `VSR_REPO` at the front of `sys.path`, imports upstream `pipelines.model`,
   `AVSRDataLoader`, `LandmarksDetector` (warnings silenced). `ImportError` → `ModelNotReadyError`.
3. Applies the UTF-8 `open` patch; imports `espnet.asr.asr_utils.parse_hypothesis`.
4. Defines `NBestAVSR(vsr_model.AVSR)` with `infer_nbest(data, n=5)`:
   - `torch.no_grad()`; `enc_feats = self.model.encode(data.to(device))`; `hyps = self.beam_search(enc_feats)`.
   - `BatchBeamSearch` already returns **every ended hypothesis sorted by score**; upstream `infer()`
     just throws away all but `[:1]`. We keep them.
   - For each hypothesis: `parse_hypothesis(h.asdict(), token_list)` → text; replace `▁` with a space;
     remove `<eos>`; collapse whitespace.
   - **Deduplicate by text**: different token sequences can spell the same words ("to day" vs "today"
     pieces), so keep only the first (best-scoring) spelling.
   - Stop at 5. Returns `[(text, score), …]`.
5. Reads the `.ini` with `ConfigParser`; device = `cuda:0` if available else `cpu`;
   `speed_rate = input v_fps / model v_fps = 25/25 = 1.0`.
6. `AVSRDataLoader("video", speed_rate, detector="mediapipe")` and `LandmarksDetector()`.
7. `NBestAVSR("video", model.pth, model.json, lm.pth, lm.json, penalty, ctc_weight, lm_weight, beam_size, device)`
   using **absolute paths** (the `.ini` paths are relative to the VSR repo, and a server must never `chdir`).

`run(clip, name)`: detector → landmarks (AssertionError → `FaceNotFoundError`); `dataloader.load_data`;
`model.infer_nbest(data)`. torchvision's `read_video` deprecation warnings are suppressed.

### 8.6 Loading and caching

```python
_load_lock = threading.Lock()

@functools.lru_cache(maxsize=1)
def _load_model() -> _Engine: return _Engine()

def load_model() -> None:
    with _load_lock: _load_model()
```

- First call builds the engine; later calls return the cached instance.
- The lock prevents two threads building two copies (≈1.2 GB GPU each) at the same time.
- If building **fails**, `lru_cache` does not cache the exception, so the next request retries. That is
  how the backend recovers if you fix the setup while it is running.

### 8.7 Frame-rate handling

- `_fps(video)` runs `ffprobe -select_streams v:0 -show_entries stream=avg_frame_rate,r_frame_rate -of json`.
  Returns a `Fraction`. If the two rates differ (typical for VFR webcam clips) it returns the **minimum**;
  unreadable → `None`.
- `transcribe()` converts whenever `_fps != 25` (including `None`) using `_to_25fps` — the **same ffmpeg
  command as the backend** — into a `mkstemp(suffix="_25fps.mp4")` file that is always deleted in `finally`.
- When called from the backend the clip is already 25 fps, so this is a cheap probe only. When called from
  `wer.py` or `test_transcribe.py` on raw recordings, it does the conversion.

### 8.8 `transcribe(video_path)` return value

```python
{"raw": nbest[0] if nbest else "",   # lowercase, no punctuation
 "nbest": [...],                      # ≤ 5 distinct strings, best first
 "time_taken": 5.7}                   # seconds, rounded to 3 decimals
```

`time_taken` covers fps conversion (if needed), face detection, crop and decoding. It **excludes** the
one-time model load and the LLM.

### 8.9 `engine/test_transcribe.py`

Loads the model (prints load time), then transcribes `data/test/test1.mp4`, `test2.mp4`, `test3.mp4`
(original ~15 fps clips, so it exercises the fps conversion). Asserts the keys are exactly
`{raw, nbest, time_taken}`, `nbest` non-empty, `nbest[0] == raw`, `len(nbest) <= 5`. Reports every clip,
then exits 1 if any failed. Run from the repo root in the vocasight env: `python engine/test_transcribe.py`.

---

## 9. Inside the pretrained model (upstream Auto-AVSR)

Source: `mpc001/Visual_Speech_Recognition_for_Multiple_Languages` (Imperial College London, Pingchuan Ma
et al.), cloned at upstream commit `5e1405d` (2023-08-17, "update readme"). We use it **unmodified**.

### 9.1 Downloaded files

| File | Size on disk | Drive file ID | Extract into |
|---|---|---|---|
| `LRS3_V_WER19.1/model.pth` + `model.json` | 1,001,908,942 B (≈ 1.0 GB) | `1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6` | `benchmarks/LRS3/models/` |
| `lm_en_subword/model.pth` + `model.json` | 215,076,928 B (≈ 215 MB) | `1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv` | `benchmarks/LRS3/language_models/` |

Manual links: http://bit.ly/40EAtyX (model), http://bit.ly/3FE4XsV (LM).

### 9.2 Visual front end (preprocessing), exactly as upstream does it

1. **Decode** the mp4 to RGB frames with `torchvision.io.read_video(pts_unit='sec')`.
2. **Face detection** — `LandmarksDetector` with MediaPipe `face_detection`, `min_detection_confidence=0.5`.
   It first runs the **full-range** model (`model_selection=1`); only if *no* frame has a face does it try the
   **short-range** model (`model_selection=0`). For each frame it keeps 4 keypoints of the detected face:
   right eye, left eye, nose tip, mouth centre. (Note: the "pick the biggest face" logic resets its max per
   detection, so with several faces it effectively takes the last one — keep one person in frame.)
3. **Fill gaps** — frames with no detection are linearly interpolated between detected frames; frames
   before the first / after the last detection copy the nearest one.
4. **Smooth** — each frame's landmarks are averaged over a window of up to ±6 frames
   (`window_margin=12`), then re-centred on that frame's own mean (reduces jitter without lagging).
5. **Align** — frame → grayscale; a partial affine (similarity) transform is estimated with
   `cv2.estimateAffinePartial2D(..., method=LMEDS)` from the 4 points to the same 4 points of a **mean
   face** (`20words_mean_face.npy`), warped to 256×256.
6. **Crop** — a 96×96 patch centred on the mouth-centre point (`start_idx=3, stop_idx=4`). If the mouth is
   too far from the expected place, upstream raises "too much bias in height/width" (→ backend 500
   `transcribe_failed`).
7. **Transform** — tensor → `/255` → `CenterCrop(88)` → `Normalize(mean=0.421, std=0.165)`. Speed rate 1.0
   means no temporal resampling.

These steps fix exactly the crop problems Generation 1 had (scale tied to lip width, no smoothing, no
alignment — see §20.5).

### 9.3 Network architecture (read from `model.json`)

| Part | Setting |
|---|---|
| Training framework | ESPnet, `e2e_asr_transformer_multitask_dual:E2E` (loaded as `e2e_asr_transformer.E2E`) |
| Input layer | `conv3d` → **Conv3dResNet**: 3D convolution over time + ResNet-18 trunk (BasicBlock [2,2,2,2]), swish activations |
| Encoder | **12 Conformer layers**, attention dim 768, 12 heads, FFN 3072, macaron FFN, conv module kernel 31, relative-position multi-head attention (`rel_mha`, "latest") |
| Decoder | 6 Transformer layers, FFN 3072 |
| Output units | `unigram5000` → 5,047 pieces + `<blank>` + `<eos>` = 5,049 |
| Training CTC weight (`mtlalpha`) | 0.1 |
| Label smoothing | 0.1 |

### 9.4 Language model

Transformer LM (`model_module: transformer`): 16 layers, 8 heads, attention units 512, embedding 128,
vocabulary 5,049 (same tokens), max length 60. Used by **shallow fusion** during beam search.

### 9.5 Decoding (`configs/LRS3_V_WER19.1.ini`)

```ini
[input]  modality=video  v_fps=25
[model]  v_fps=25  model_path=…/LRS3_V_WER19.1/model.pth  rnnlm=…/lm_en_subword/model.pth
[decode] beam_size=40  penalty=0.0  maxlenratio=0.0  minlenratio=0.0  ctc_weight=0.1  lm_weight=0.3
```

Upstream builds a `BatchBeamSearch` with score weights **decoder = 1 − ctc_weight = 0.9, ctc = 0.1,
lm = 0.3, length_bonus = penalty = 0.0**, `sos = eos = odim − 1`, pre-beam on the decoder score.

### 9.6 What the numbers mean for us

- 19.1 % WER is on **TED talks, spoken aloud, mostly frontal, good video**. Our input is a laptop webcam,
  possibly silent mouthing, by speakers outside LRS3. Expect worse — that is what `eval/wer.py` measures.
- The model has never been fine-tuned on our clips (that is Phase 3 future work).

---

## 10. The backend (`backend/`) in depth

### 10.1 `backend/main.py` (real)

**Startup.** Adds the repo root to `sys.path` (so `python backend/main.py` works too), imports `engine`
and `eval.correct.correct`. Constants: `TARGET_FPS = 25`, `MIN_CLIP_S = 0.5`, `MAX_CLIP_S = 15.0`.

**Logging.** Logger `uvicorn.error.vocasight` (a child of uvicorn's logger, so lines appear in the uvicorn
console with its format). `eval/correct.py` logs under `uvicorn.error.vocasight.correct`.

**Lifespan.** On startup: logs "Loading lip-reading model…", runs `engine.load_model` in a thread,
logs the load time. If it raises `ModelNotReadyError`, it logs an error but **keeps serving**: `/health`
still answers and `/transcribe` returns 503 (and retries the load on each request).

**CORS.** `allow_origins=["*"]`, all methods, all headers — fine for a local demo, not for a public deployment.

**Concurrency.** The endpoint is `async`. Blocking work (ffmpeg, the model, the LLM) runs in worker threads
via `asyncio.to_thread`, so the event loop stays free (e.g. `/health` answers during inference).
`_infer_lock` (a `threading.Lock`) makes model calls **one at a time**: there is one model on one GPU, and
concurrent requests simply queue.

**Helpers.**

| Function | Does | Errors |
|---|---|---|
| `error(status, code, message)` | Builds `{"error": {"code", "message"}}` JSONResponse | — |
| `ClipError(status, code, message)` | Exception carrying an API error | — |
| `to_25fps_mp4(src, dst)` | `ffmpeg -y -loglevel error -i src -r 25 -an -c:v libx264 -pix_fmt yuv420p dst` | no ffmpeg → 503 `model_not_ready`; non-zero exit / missing / empty output → 422 `bad_video` (first 300 chars of stderr) |
| `duration_s(clip)` | `ffprobe -show_entries format=duration` | unparsable → 422 `bad_video` |
| `prepare_clip(src, dst)` | convert + check `0.5 ≤ dur ≤ 15` | → 400 `bad_clip` "Clip is X s long; it must be between 0.5 and 15 s" |
| `run_engine(clip)` | `engine.transcribe` under `_infer_lock` | — |

**Endpoint order of checks** (`POST /transcribe`): history → save upload → empty → convert → duration →
engine (`FaceNotFoundError` → 422 `no_face` with "Face the camera and try again."; `ModelNotReadyError` →
503; `ValueError` → 422 `bad_video`; anything else → logged with traceback and 500
`transcribe_failed` "`<ExceptionType>: <message>`") → LLM correction (cannot fail) → 200.

**Running directly.** `python backend/main.py` runs uvicorn on **0.0.0.0:8000** (reachable from the LAN),
whereas `run_backend.ps1` defaults to **127.0.0.1** (this machine only).

### 10.2 `backend/mock_main.py`

- Same routes, same CORS, no ML imports.
- `/health` → `{"status": "ok", "mock": true}`.
- `/transcribe` reads the upload; empty → 400 `empty_video`. Otherwise sleeps a random **0.5–1.0 s** and
  returns the next of **4 canned answers** (cycled with `itertools.cycle`):

  | nbest[0] (= raw) | corrected | nbest size |
  |---|---|---|
  | how are you doing today | How are you doing today? | 5 |
  | can i half some wader | Can I have some water? | 5 |
  | see you tomorrow morning | See you tomorrow morning. | 4 |
  | i am feeling tied | I am feeling tired. | 3 |

- `time_taken` = the random delay. It **ignores** `history` (no `bad_history`/`bad_clip`/`no_face` errors).
- Needs only `fastapi`, `uvicorn[standard]`, `python-multipart`; runs in any Python ≥ 3.10.

### 10.3 `run_backend.ps1`

```powershell
.\run_backend.ps1 [-Port 8000] [-BindHost 127.0.0.1] [-Reload]
```

1. Stops with an error if `~\.venvs\vocasight\Scripts\Activate.ps1` doesn't exist.
2. Activates that env.
3. Warns (does not stop) if `ffmpeg` is not on PATH ("/transcribe will return 503 model_not_ready").
4. Sets `PYTHONUTF8=1`, `cd`s to the repo root (so `backend.main` is importable).
5. Runs `python -m uvicorn backend.main:app --host <BindHost> --port <Port>`; `-Reload` adds
   `--reload --reload-dir backend` (only reloads on backend changes — avoids reloading the model when
   you edit the frontend).
6. Switches `$ErrorActionPreference` to `Continue` before starting: uvicorn logs to stderr, and in
   PowerShell 5.1 `Stop` would turn that stderr into a terminating error and kill the server.

macOS/Linux equivalent: activate the env and run `python -m uvicorn backend.main:app --port 8000` from the repo root.

---

## 11. API contract (full reference)

Source of truth: [`docs/api.md`](api.md). Both backends implement it. **Any change must be announced to
the whole team before merging.**

### 11.1 `POST /transcribe`

Request: `multipart/form-data`

| Field | Type | Required | Notes |
|---|---|---|---|
| `video` | file | yes | One clip of one face. webm (MediaRecorder), mp4, mov… Converted to 25 fps mp4 by the backend. |
| `history` | text | no | JSON array of strings: the last few chat sentences, e.g. `["Hi there.", "How are you?"]`. Default `[]`. Only the last 5 non-empty items are used. |

Response `200`:

```json
{
  "raw": "can i half some wader",
  "nbest": ["can i half some wader", "can i have some wader", "can i half some water",
            "can i have some water", "can i half the wader"],
  "corrected": "Can I have some water?",
  "time_taken": 1.84
}
```

| Field | Type | Meaning |
|---|---|---|
| `raw` | str | Best lip-reading hypothesis, lowercase, no punctuation. Always `nbest[0]`. |
| `nbest` | str[] | Up to 5 distinct hypotheses, best first. |
| `corrected` | str | LLM's pick / minimal repair, sentence case with punctuation. **Equals `raw`** when there's no key, the LLM fails, times out (3 s), or its reply is rejected. |
| `time_taken` | float | Seconds inside `engine.transcribe` only. |

### 11.2 Errors

Body: `{"error": {"code": "<code>", "message": "<text>"}}`

| Status | Code | When | Frontend title shown |
|---|---|---|---|
| 400 | `empty_video` | Uploaded file is 0 bytes | "Nothing was recorded" |
| 400 | `bad_history` | `history` not a JSON array of strings | "Something went wrong sending the chat context" |
| 400 | `bad_clip` | Converted clip < 0.5 s or > 15 s | "That clip was too short or too long" |
| 422 | `bad_video` | ffmpeg can't read/convert, or duration unreadable | "The video couldn't be read" |
| 422 | `no_face` | No face in any frame | "I couldn't see your face" |
| 500 | `transcribe_failed` | Model raised anything else | "Something went wrong while reading your lips" |
| 503 | `model_not_ready` | Weights/deps/ffmpeg missing | "The lip-reading model isn't ready" |
| 422 | *(FastAPI default)* | Missing `video` field etc. — body is `{"detail": …}`, not the format above | generic "Something went wrong" |

Client-side-only codes (frontend `ApiError`): `network` (fetch failed), `timeout` (60 s), `server`
(non-2xx without our error body), `listen` (speech recognition failed).

### 11.3 `GET /health`

`{"status": "ok", "mock": true|false}`. It only says the server is up — **not** that the model loaded.
(If the model failed to load at startup, the pill still says "Lip-reading model online"; the first
`/transcribe` then returns 503.)

### 11.4 Try it with curl

```bash
curl http://localhost:8000/health
curl -F "video=@data/test/test1.mp4" -F 'history=["Hello!"]' http://localhost:8000/transcribe
```

---

## 12. LLM correction (`eval/correct.py`) in depth

### 12.1 Why

Beam search already finds visually equivalent alternatives ("can i **half** some **wader**" vs "can i
**have** some **water**"), and the decoder's LM only sees the current sentence. An instruction-tuned LLM
that sees **(a)** the ranked guesses and **(b)** the recent conversation can choose the one that makes
sense, or fix look-alike sounds. This is "generative error correction over n-best", made viseme-aware.

### 12.2 Signature and guarantees

```python
correct(nbest: list[str], history: list[str]) -> str
```

- Empty/blank guesses are removed first; if none remain → returns `""`.
- **Never raises, never blocks more than ≈3 s.** Returns `nbest[0]` unchanged when: no API key; the call
  times out; any exception (network, 401 bad key, 429 rate limit…); or the reply is unusable.

### 12.3 Constants

| Name | Value |
|---|---|
| `API_KEY_ENV` | `LLM_API_KEY` |
| `MODEL_ENV` | `LLM_MODEL` |
| `DEFAULT_MODEL` | `openai/gpt-oss-20b` (Groq's Llama 3.x models were retired 2026-08-16) |
| `TIMEOUT_S` | 3.0 |
| `MAX_HISTORY` | 5 |

### 12.4 The prompt (verbatim)

System:

```
You fix the output of a lip-reading model. You get the recent conversation and a ranked list of the
model's guesses for one spoken sentence (best first). The guesses are lowercase, unpunctuated, and may
contain errors between words that look the same on the lips: p/b/m, f/v, t/d/n, k/g, s/z, ch/j/sh,
and similar.

Use the conversation to choose the guess the speaker most likely said. If no guess fits, minimally
repair the best one by swapping look-alike sounds. Do not add new meaning, extra words, or commentary,
and do not answer the speaker.

Reply with only that one sentence, in normal sentence case with punctuation.
```

User (built by `build_prompt`):

```
Recent conversation (oldest first):
- Have a good night!
(or "(no previous messages)")

Lip-reading guesses (best first):
1. see you tomorrow mourning
2. see you tomorrow morning
```

### 12.5 The provider

`GroqProvider` (behind a tiny `Provider` protocol with `complete(system, user) -> str`, so another provider
can be dropped in later):

| Parameter | Value | Why |
|---|---|---|
| Client | `Groq(api_key, timeout=3.0, max_retries=0)` | One attempt must fit the budget. |
| `temperature`, `seed` | 0, 0 | Repeatable results for evaluation. |
| `max_completion_tokens` | 512 | Includes hidden reasoning tokens. |
| `reasoning_effort` | `"low"` | gpt-oss is a reasoning model; keep it fast. |
| `include_reasoning` | `False` | Only the answer comes back. |

Caching: `_load_dotenv()` reads `REPO_ROOT/.env` once (doesn't override variables already set; silently
skipped if `python-dotenv` isn't installed). `_provider(key, model)` is `lru_cache(maxsize=4)` so the HTTP
connection is reused between requests. `get_provider()` returns `None` when the key is blank.

### 12.6 The deadline

The SDK timeout is **per network phase**, not total, so `_call_with_deadline` runs the call in a
one-thread `ThreadPoolExecutor` and waits `result(timeout=3.0)`. On timeout it returns immediately and
shuts the pool down with `wait=False` (the stuck call dies on its own SDK timeout).

### 12.7 Cleaning the reply (`_clean`)

1. Take the first non-empty line, strip surrounding quotes.
2. Remove leading list numbering (`"2. I would like…"` → `"I would like…"`).
3. **Reject** if it has more words than the longest guess **+ 2** (the model answered or rambled
   instead of correcting).
4. Reject if empty. Rejection → `nbest[0]` with a warning log.

### 12.8 `eval/test_correct.py` — live test

Needs `LLM_API_KEY`. Makes one warm-up call (TLS setup, not timed), then 8 cases. **Pass** = normalised
output equals the expected sentence **and** starts with a capital **and** ends with `.`, `?` or `!`.

| # | n-best | History | Expected | Tests |
|---|---|---|---|---|
| 1 | …glass of wine / …glass of water | "You look thirsty" | I would like a glass of water. | Context beats rank 1 |
| 2 | …water / …wine | "Dinner is ready. We have red or white with the steak." | I would like a glass of wine. | Same pair, opposite context |
| 3 | can i half some wader / can i have some wader / can i half some water | — | Can I have some water? | Repair beyond any one guess |
| 4 | see you tomorrow mourning / …morning | "Have a good night!" | See you tomorrow morning. | Homophones |
| 5 | mass me the ben / pass me the ben / mass me the pen | "Can you sign this form for me?" | Pass me the pen. | p/b/m class, combine guesses |
| 6 | i drive a fan to work / …van… | "How do you get to the office?" | I drive a van to work. | f/v |
| 7 | how are you doing today / … | — | How are you doing today? | Don't break a correct guess |
| 8 | can you call my mother please / …brother… | "I don't feel well." | Can you call my mother please? | Keep rank 1 when neutral |

Then fallbacks: **no key** and **invalid key** must return `nbest[0]` within 3.5 s; **empty n-best** must
return `""`. Prints pass count and latency avg/min/max; exit code 1 on any failure.

### 12.9 Known LLM problems (observed)

1. **Empty replies** sometimes (reasoning tokens use up the budget) → fallback to `nbest[0]`.
2. **Free-tier rate limits** (HTTP 429) appear quickly → fallback.
3. **History copying**: the LLM sometimes returns a sentence *from the chat history* instead of
   correcting the new clip. That wrong sentence is shown; the user recovers with the chips.
   Candidate fix: reject outputs that equal a history line but are far from every guess (edit distance).

---

## 13. The frontend (`frontend/`) in depth

### 13.1 Files

| File | Role |
|---|---|
| `index.html` | `<html lang="en">`, viewport, `theme-color #f4f3f8`, `color-scheme light`, description meta, inline SVG favicon (purple rounded square with 5 white "sound bars"), preconnect + Google Fonts (Inter 400/500/600/700; Inter Tight 300, 900, italic 900), `#root`, `/src/main.jsx`. |
| `vite.config.js` | `@vitejs/plugin-react`, `server.port = 5173`. |
| `src/main.jsx` | `ReactDOM.createRoot(#root).render(<React.StrictMode><App/></React.StrictMode>)`, imports `styles.css`. |
| `src/api.js` | Backend client (below). |
| `src/App.jsx` | All UI logic (≈400 lines). |
| `src/styles.css` | All styling (§14). |
| `.env.example` | `VITE_API_BASE_URL=http://localhost:8000`. |

Scripts: `npm run dev` (dev server, http://localhost:5173), `npm run build` (→ `dist/`), `npm run preview`.

### 13.2 `api.js`

- `API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"` (Vite only exposes
  variables starting with `VITE_`; restart `npm run dev` after editing `.env`).
- `TIMEOUT_MS = 60_000` (inference ≈ 6–8 s; leaves room for a cold start).
- `class ApiError extends Error { code, status }`.
- `transcribeClip(blob, history = [])`:
  - extension `mp4` if the blob type contains "mp4", else `webm`; field names `video` (`clip.<ext>`) and `history` (JSON).
  - `AbortError` → `ApiError("timeout")`; other fetch failure → `ApiError("network", "Cannot reach <url>")`.
  - Non-OK → `ApiError(error.code || "server", error.message || "Request failed (<status>)", status)`.
  - OK → returns the data, making sure `nbest` is a non-empty array (falls back to `[raw]`).
- `health()` → JSON or `null` (3 s timeout, never throws).

### 13.3 Constants in `App.jsx`

| Name | Value | Why |
|---|---|---|
| `MAX_SECONDS` | 15 | Displayed limit. |
| `AUTO_STOP_SECONDS` | 14.5 | Backend measures *after* conversion and MediaRecorder adds a bit on stop, so stop early. |
| `MIN_SECONDS` | 0.5 | Shorter recordings are rejected client-side. |
| `HISTORY_SIZE` | 5 | Messages sent as context. |
| `SpeechRecognition` | `window.SpeechRecognition \|\| window.webkitSpeechRecognition` | Feature detection. |
| `TIPS` | 4 tips (icon, title, text) | Face the camera · Light in front · Arm's length (50–70 cm) · Natural lip movement. |
| `ERRORS` | code → [title, hint] | See §11.2. |
| `QUESTION_START` | regex of how/what/where/when/why/who/which/can/could/would/will/shall/should/do/does/did/is/are/am/was/were/have/has/may | Decides "?" vs "." in `toSentence`. |

### 13.4 State

| State / ref | Values | Purpose |
|---|---|---|
| `phase` | `idle` → `recording` → `reading` → `idle` | Main state machine. |
| `elapsed` | seconds | Recording timer and "Reading lips… N s". |
| `messages` | array of message objects | The chat. |
| `messagesRef` | mirror of `messages` | So `history()` reads the latest value inside callbacks. |
| `error` | `{code, title, hint, detail}` or null | Error card. |
| `backend` | `checking` / `real` / `mock` / `offline` | Status pill. |
| `camError` | string | Camera problem message (replaces the video). |
| `listening`, `interim` | bool, string | Listen state and live partial transcript. |
| `streamRef`, `recorderRef`, `chunksRef`, `recognitionRef`, `videoRef`, `chatEndRef`, `startedAtRef` | refs | Media objects and DOM. |

Message shapes:

```js
// mine (lip-read)
{ id, from: "me", text, corrected, raw, nbest, modelTime, totalTime }
// theirs (Listen)
{ id, from: "them", text }
```

### 13.5 Effects

1. **Camera** (on mount): no `getUserMedia` → "This browser can't use the camera. Use Chrome or Edge."
   Errors: `NotAllowedError` → "Camera access is blocked. Allow the camera in the address bar, then reload.";
   `NotFoundError` → "No camera found. Plug one in and reload."; other → "Camera unavailable: …".
   Cleanup stops all tracks.
2. **Health** (on mount): check now and every 10 s.
3. **Timer** (when `phase` changes and isn't idle): 100 ms interval; auto-stop at 14.5 s while recording.
4. **Auto-scroll** to the bottom when messages, phase or interim text change.

### 13.6 Recording and sending

- `startRecording()` only when the stream exists and `phase === "idle"`; clears the error and chunks;
  stores `rec.startedAt`; `rec.start()` (no timeslice → one chunk at stop).
- `onstop` computes the real duration; < 0.5 s → local `bad_clip` error "That was too short — Hold Record
  for the whole sentence (at least half a second)."; else `send(blob)`.
- `send()` measures `totalTime` (upload + server + response), builds the message, and always returns to `idle`.
- The **Record** button is disabled when there's a camera error or while reading; it reads
  Record / Stop / "Reading lips…". **Listen** is disabled while recording or if the API is missing.

### 13.7 "Did you mean" chips (`MyMessage`)

```
candidates = [corrected] + [toSentence(g) for g in nbest]
show each candidate whose normalised form is not already shown and not a duplicate
chip label = the raw guess (lowercase) for n-best items, the sentence for the LLM item
click → replace this message's text with that sentence
```

Normalisation (`norm`) = lowercase, keep `[a-z0-9' ]`, collapse spaces — the same rule as `eval/wer.py`
and `test_correct.py`. Because the edited `text` is what goes into `history()`, a user's correction also
improves the LLM context for the next sentence.

### 13.8 `toSentence(guess)`

`norm` → `\bi\b` → "I", `i'm/i'll/i'd/i've` → "I'm/…" → capitalise first letter → add "?" if it starts
with a question word, else ".". Example: `"can i have some water"` → `"Can I have some water?"`.

### 13.9 Listen

New `SpeechRecognition` each time: `lang = "en-US"`, `interimResults = true`, `continuous = false` (stops
after one utterance). Interim text shows as a pending "Listening…" bubble; the final text (first letter
capitalised) becomes a "them" message. Errors (except `aborted`) show a card: `no-speech` → "I didn't hear
anything…", `not-allowed` → microphone blocked, `audio-capture` → no microphone, `network` → needs internet.
Pressing again while listening stops it.

### 13.10 Layout

- **Header**: purple round logo (AudioLines icon) + "VocaSight" + tagline; status pill on the right
  (tooltip = backend URL).
- **Left column** (3fr): camera card (REC badge `REC m:ss.s / 0:15.0`, progress bar, "Reading lips…"
  overlay with spinner and "N s · usually about 8 s"), controls (Record 2fr | Listen 1fr), error card, tips grid.
- **Right column** (2fr): sticky "Conversation" panel; empty state ("Press Record, say one short sentence,
  then press Stop. The other person can press Listen to reply by voice."), bubbles, pending bubbles with a
  three-dot typing animation.
- Under 900 px: single column, chat not sticky, max 70vh; tips in one column.

### 13.11 Accessibility details

- Chat is an `aria-live="polite"` region; the error card is `role="alert"`; decorative icons are `aria-hidden`.
- Dismiss button has `aria-label="Dismiss"`; all touch targets ≥ 40–60 px tall.
- `:focus-visible` ring 3 px `--accent-deep`.
- Contrast: body text `--ink` on white/glass (AA); white text only on `--accent`/`--danger` at 19 px bold.
- `prefers-reduced-motion: reduce` disables all animations and transitions.

---

## 14. Visual design system

Theme name: **"light lavender glass"** (commit `fe95d5a`). All in `frontend/src/styles.css`.

### 14.1 Tokens (CSS custom properties)

| Token | Value | Use |
|---|---|---|
| `--bg-page` | `#f4f3f8` | Page background |
| `--page-gradient` | `linear-gradient(135deg, #d4cce8 0%, #e2dbf0 45%, #f1e4f2 80%, #e6ecf8 100%)` | Body (fixed) |
| `--glass` | `rgba(255,255,255,0.72)` | Tips + chat panels |
| `--glass-border` | `rgba(255,255,255,0.8)` | |
| `--blur` | `blur(18px)` | `backdrop-filter` |
| `--ink` | `#1e1a2e` | Main text |
| `--ink-muted` | `#58526c` | Secondary text |
| `--accent` | `#9b5de5` | Record button, logo, progress, typing dots |
| `--accent-hover` | `#7a45d1` | |
| `--accent-deep` | `#6c3fc4` | Focus ring, chip text, spinner |
| `--accent-glow` | `#c69af7` | Glows, empty-state icon |
| `--accent-tint` | `#efe7fb` | "me" bubbles, hover backgrounds |
| `--danger` | `#e5383b` | Stop button, REC dot, error border, offline dot |
| `--ok` | `#1f9d55` | "model online" dot |
| `--warning` | `#e0a100` | "mock" dot |
| `--shadow` / `--shadow-lg` | `0 8px 32px` / `0 16px 48px rgba(60,33,120,.12/.18)` | |
| `--ease` | `cubic-bezier(0.2, 0.7, 0.2, 1)` | Transitions |

Typography: Inter (body, 16 px, line-height 1.5); Inter Tight 900 for the title (28 px) and "Reading lips…" (26 px).
Decorative blurred blobs (`body::before/after`, `#c9a8f5` and `#f5c8e8`, 70 px blur, opacity 0.4) sit behind everything.

### 14.2 Notable component rules

- Camera: width `min(100%, 62vh × 4/3)`, 24 px radius, 4 px white border, `object-fit: contain`, preview
  mirrored with `transform: scaleX(-1)`. While recording: accent border + pulsing glow (`ring` animation).
- Buttons are pills (`border-radius: 999px`), 60 px tall, press-scale 0.97.
- Bubbles: max 85 % width, 20 px radius with a 6 px "tail" corner; my sentence is 26 px bold.
- Animations: `spin`, `pulse`, `bounce` (typing dots, staggered 0.15 s), `fade-up` (new bubbles/errors), `ring`.

---

## 15. Evaluation tooling (`eval/`)

### 15.1 `sentences.txt` — the 30 evaluation sentences

Everyday, assistive, 2–6 words, lowercase, no punctuation:

```
 0 how are you doing today        10 see you tomorrow morning       20 good morning everyone
 1 can i have some water          11 the weather is nice today      21 how was your day
 2 i am feeling very tired        12 i am hungry                    22 i love this song
 3 what time is it now            13 turn off the lights please     23 can we talk later
 4 please call my mother          14 let us go for a walk           24 my head hurts
 5 thank you so much              15 what is your name              25 where are my keys
 6 i need to see a doctor         16 i do not understand            26 it is too cold in here
 7 where is the bathroom          17 please speak more slowly       27 have a good night
 8 i would like some tea          18 i will be back soon            28 i am very happy today
 9 can you help me please         19 open the window please         29 please close the door
```

(Indices are 0-based, matching the clip file names `0.mp4 … 29.mp4`.)

### 15.2 `record.py` — collecting clips

```bash
python eval/record.py --speaker alice [--camera 0] [--start 0] [--out data/clips]
```

| Key (in the preview window) | Action |
|---|---|
| SPACE | start recording / stop and save |
| R | redo: discard the take in progress (only while recording) |
| N | skip to the next sentence (only when not recording) |
| Q / ESC | quit (an unfinished take is deleted) |

Details that matter:
- Output: `data/clips/<speaker>/<idx>.mp4` (codec `mp4v`) and `transcripts.csv` with header `idx,file,text`
  (appended; header written only when the file is new).
- **Fixed 25 fps regardless of the camera**: while recording, on every 40 ms tick the latest frame is written,
  duplicating or dropping frames as needed. So the clip duration matches real time.
- Frames are **not mirrored** (Generation 1's recorder mirrored them — a bug, see §20).
- The overlay (counter `[i/30] speaker`, sentence, status line, red dot) is drawn **only on the preview copy**;
  saved frames are clean.
- `--start N` resumes from sentence N. Re-recording a sentence overwrites its mp4 but appends a second CSV row —
  clean duplicates out of `transcripts.csv` before evaluating.

Workflow: all three team members record all 30 sentences → 90 clips. Clips and CSVs go to the **shared
Drive, never git**. A trial run exists locally in `data/trial/me/` (2 clips).

### 15.3 `wer.py` — measuring accuracy

```bash
python eval/wer.py [--clips data/clips] [--out results/wer.csv] [--corrected]
```

- Must run in `~/.venvs/vocasight` (it imports the engine) and needs `jiwer` installed.
- Finds every `data/clips/*/transcripts.csv`; the folder name is the speaker.
- For each clip: `transcribe()` → normalise reference and hypothesis (lowercase, keep `[a-z0-9' ]`,
  collapse spaces) → per-clip `wer_raw` (empty hypothesis = 1.0).
- `--corrected`: also runs `correct(nbest, history)`, where `history` is **that speaker's previous corrected
  outputs in order** (a simulated conversation), and computes `wer_corrected`.
- Prints a table: `speaker  clips  WER_raw  [WER_corrected]` per speaker and `OVERALL`. These are
  **corpus-level** WERs (`jiwer.wer` over all refs/hyps of that group, empty hyps replaced by `<empty>`),
  not averages of per-clip WER.
- Writes `results/wer.csv`: `speaker, file, ref, raw, time_taken, wer_raw[, corrected, wer_corrected]`.

**Status:** no WER numbers exist yet — the 90 clips haven't all been recorded and `results/` doesn't exist.
Do not quote any WER for our data until this has been run.

### 15.4 Suggested extra metrics (not implemented yet)

Oracle n-best WER (best of 5 — the ceiling for any re-ranker), CER (`jiwer.cer`), sentence exact-match
accuracy, bootstrap confidence intervals, paired raw-vs-corrected test, a fixed/broken/unchanged breakdown
of LLM corrections, history ablation (empty history), LLM fallback rate. See `docs/research_paper_notes.md` §8.

---

## 16. Installation and running

### 16.1 Quick start: mock backend + frontend (no GPU, ≈5 minutes)

Requires Python 3.10+ and Node 18+.

```bash
# Terminal 1 — mock backend
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install fastapi "uvicorn[standard]" python-multipart
python backend/mock_main.py            # http://localhost:8000

# Terminal 2 — frontend
cd frontend
cp .env.example .env                   # VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev                            # http://localhost:5173
```

Open http://localhost:5173 in Chrome or Edge, allow the camera. The pill should say **Mock backend**.

### 16.2 Real backend: one-time setup per machine

Full details and reasons are in [`engine/README.md`](../engine/README.md). Summary:

1. **Python 3.10 env, outside the repo**
   ```bash
   # with uv (no system 3.10 needed):
   uv venv --python 3.10 --prompt vocasight --seed ~/.venvs/vocasight
   & "$HOME\.venvs\vocasight\Scripts\activate"      # PowerShell
   # or conda: conda create -y -n vocasight python=3.10 && conda activate vocasight
   ```
2. **Clone the VSR repo**
   ```bash
   git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages third_party/Visual_Speech_Recognition_for_Multiple_Languages
   ```
3. **Install, in this order** (later pins downgrade earlier installs):
   ```bash
   pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126   # or /whl/cpu
   python -c "import torch; print(torch.cuda.is_available())"      # True on a working GPU setup
   pip install -r third_party/Visual_Speech_Recognition_for_Multiple_Languages/requirements.txt mediapipe
   pip install mediapipe==0.10.21 opencv-python==4.11.0.86
   pip install gdown
   pip check                                                       # should report no broken requirements
   ```
   Plus **ffmpeg** on PATH (`ffmpeg -version`). Windows: `winget install Gyan.FFmpeg`, then open a new terminal.
4. **Download the weights** (run inside the VSR repo folder, then extract each zip *into the parent folder*):
   ```bash
   gdown 1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6    # LRS3_V_WER19.1.zip  → benchmarks/LRS3/models/
   gdown 1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv    # lm_en_subword.zip   → benchmarks/LRS3/language_models/
   ```
   Result: `benchmarks/LRS3/models/LRS3_V_WER19.1/model.{pth,json}` and
   `benchmarks/LRS3/language_models/lm_en_subword/model.{pth,json}`.
5. **Backend + eval packages**
   ```powershell
   ~/.venvs/vocasight/Scripts/python -m pip install -r backend/requirements.txt
   ~/.venvs/vocasight/Scripts/python -m pip install opencv-python==4.11.0.86   # re-pin if it was upgraded
   ```
6. **Optional LLM key**: `cp .env.example .env` and set `LLM_API_KEY=gsk_...` (Groq).
7. **Sanity checks**
   ```powershell
   python engine/test_transcribe.py      # 3 clips → text
   python eval/test_correct.py           # only with a key
   # upstream CLI (from the VSR repo dir, clip must be 25 fps):
   python infer.py config_filename=configs/LRS3_V_WER19.1.ini data_filename=<clip.mp4> detector=mediapipe
   ```
   Known good result (2026-11-30): `data/test/test1_25fps.mp4` → `HOW ARE YOU DOING TODAY`.

### 16.3 Running the real system

```powershell
.\run_backend.ps1                  # Terminal 1: loads the model once (watch for "Model loaded in X s"), serves :8000
cd frontend; npm run dev           # Terminal 2: same frontend as with the mock
```

The pill should say **Lip-reading model online**. Wait until the backend log shows the model is loaded
before the first recording (otherwise the first request also pays the load time).

### 16.4 "Is everything working?" checklist

- [ ] `curl http://localhost:8000/health` → `{"status":"ok","mock":false}`
- [ ] Backend log shows `Model loaded in … s` (not `Model NOT loaded`)
- [ ] Browser asks for the camera; preview is visible and mirrored
- [ ] Record "how are you doing today" → bubble appears in ≈ 6–8 s with chips
- [ ] Backend log line shows the engine and LLM times; the LLM time is < 3 s
- [ ] Listen → speak → a "Heard" bubble appears

---

## 17. Configuration and environment variables

| Variable | File | Read by | Default | Meaning |
|---|---|---|---|---|
| `LLM_API_KEY` | repo-root `.env` (or the environment) | `eval/correct.py` | empty → correction skipped | Groq key, starts with `gsk_`. **Never commit.** |
| `LLM_MODEL` | repo-root `.env` | `eval/correct.py` | `openai/gpt-oss-20b` | Any Groq chat model id. |
| `API_BASE_URL` | repo-root `.env` | nobody (documentation only) | `http://localhost:8000` | Copy its value into `frontend/.env`. |
| `VITE_API_BASE_URL` | `frontend/.env` | `frontend/src/api.js` (build-time) | `http://localhost:8000` | Where the browser sends requests. |
| `PYTHONUTF8` | set by `run_backend.ps1` and `engine/transcribe.py` | Python | `1` | UTF-8 mode for child processes. No longer needed by hand. |
| `-Port`, `-BindHost`, `-Reload` | `run_backend.ps1` params | uvicorn | 8000, 127.0.0.1, off | Server options. |

Values hard-coded in code (change = code change + PR):

| What | Value | Where |
|---|---|---|
| Model frame rate | 25 fps | `engine/transcribe.py`, `backend/main.py`, `eval/record.py` |
| n-best size | 5 | `engine/transcribe.py` `NBEST` |
| Clip length | 0.5–15 s (backend), 0.5 s / auto-stop 14.5 s (frontend) | `backend/main.py`, `App.jsx` |
| Beam / CTC / LM weights | 40 / 0.1 / 0.3 | upstream `.ini` |
| LLM deadline / history | 3.0 s / 5 messages | `eval/correct.py` |
| Frontend request timeout | 60 s | `api.js` |
| Health poll | 10 s (3 s timeout) | `App.jsx`, `api.js` |
| Camera request | 640×480, ideal 30 fps, no audio | `App.jsx` |
| Listen language | `en-US` | `App.jsx` |

---

## 18. Errors: complete matrix and troubleshooting

### 18.1 Setup / environment problems

| Symptom | Cause | Fix |
|---|---|---|
| `pip install mediapipe` fails | Python 3.13+ | Use the 3.10 env. |
| `AttributeError: module 'torchvision.io' has no attribute 'read_video'` | torchvision too new | `pip install torchvision==0.22.1` (with torch 2.7.1). |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | mediapipe ≥ 0.10.30 | `pip install mediapipe==0.10.21`. |
| numpy 2 import errors | opencv 5.x pulled numpy 2 | `pip install opencv-python==4.11.0.86` (and `numpy<2`). |
| `UnicodeDecodeError` reading the token file | Windows cp1252 | Handled by `_utf8_open` in the engine; for the upstream CLI set `PYTHONUTF8=1`. |
| `torch.cuda.is_available()` is False | CPU wheel or driver issue | Reinstall from the `cu126` index; check `nvidia-smi`. Works on CPU but slowly. |
| `run_backend.ps1`: "Env not found" | No `~/.venvs/vocasight` | Do §16.2 step 1. |
| `run_backend.ps1` won't run (execution policy) | PowerShell script policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (or run the uvicorn command by hand). |
| `ModuleNotFoundError: jiwer` in `wer.py` | not installed in the vocasight env | `pip install jiwer`. |
| gdown "unrecognized --fuzzy" / can't download | gdown 6.x | Pass the file ID, not a URL; or download manually. |

### 18.2 Runtime problems (what the user sees → what to do)

| UI message | Code | Likely cause | Fix |
|---|---|---|---|
| Backend offline (pill) / "Can't reach the backend" | `network` | Backend not running, wrong URL/port, firewall | Start `run_backend.ps1`; check `VITE_API_BASE_URL`; restart `npm run dev` after editing `.env`. |
| "The lip-reading model isn't ready" | `model_not_ready` | Weights missing, wrong env, ffmpeg missing | Check the backend startup log; §16.2. |
| "I couldn't see your face" | `no_face` | Face out of frame, too dark, backlit | Follow the tips; light in front; 50–70 cm. |
| "That clip was too short or too long" | `bad_clip` | < 0.5 s or > 15 s | One short sentence. |
| "That was too short" | local | Stopped < 0.5 s after starting | Hold Record for the whole sentence. |
| "The video couldn't be read" | `bad_video` | Corrupt/odd recording | Record again; reload the page. |
| "Something went wrong while reading your lips" | `transcribe_failed` | Model exception (e.g. "too much bias in height" when the face is at the edge) | Centre your face; check the backend traceback. |
| "The backend took too long" | `timeout` | > 60 s: cold start, CPU-only, or a queue of requests | Wait for the model to load; use a GPU. |
| Camera blocked / not found | — | Permission or hardware | Allow in the address bar / plug in, then reload. |
| "Listening failed" | `listen` | No mic, mic blocked, no internet, silence | See the hint shown. |
| Sentence copied from earlier in the chat | — | LLM history-copying | Click the right chip. |
| Corrected text = raw guess, every time | — | No key, 429, or timeouts | Check `.env` and the backend warnings `[correct] …`. |

---

## 19. Performance and resource numbers

Measured 2026-11-30 on an **RTX 4050 Laptop GPU (6 GB), CUDA**, 3.1 s clip (77 frames at 25 fps), using
the upstream CLI:

| Stage | Time |
|---|---|
| Whole cold `infer.py` run | ≈ 21.7 s |
| Python imports (torch, mediapipe…) — once | ≈ 6.2 s |
| Model + LM load to GPU — once | ≈ 4.5 s |
| MediaPipe detection (77/77 frames had a face) | ≈ 2.1 s |
| Mouth crop + video load | ≈ 1.4 s |
| Beam-search decode (beam 40, with LM) | ≈ 2.1 s (2.5 s first call) |
| **Per clip, model already loaded** | **≈ 5.7 s** |

- Detection and cropping are **CPU-bound and ≈ 60 %** of per-clip time — the first thing to optimise.
- GPU memory for model + LM ≈ **1.2 GB**.
- End-to-end in the app: ≈ 6 s engine + ffmpeg + up to 3 s LLM + upload ≈ "usually about 8 s" (UI text).
- Mock backend: 0.5–1.0 s.
- CPU-only: "much slower" — not measured yet.
- Requests are processed **one at a time** (GPU lock).

---

## 20. Generation 1: the legacy prototype

Kept for history, comparison and the research paper: folder `legacy/` and git tag **`v1-prototype`**
(commit `0bb2ab8`, 2026-11-28). Full post-mortem: [`legacy/ANALYSIS.md`](../legacy/ANALYSIS.md). **Do not
build on it**; it is frozen.

### 20.1 What it was

A **closed-vocabulary phrase classifier**: the user silently mouths one of a few fixed phrases, the model
picks one class, the app shows it and speaks it (pyttsx3 / browser speechSynthesis), with an emergency
banner + alarm for phrases like "Call for help".

```
webcam 640×480 → JPEG q=0.7 over WebSocket (~15 fps, throttled by server replies)
→ MediaPipe Face Mesh, 40 lip landmarks
→ square box = 1.6 × max(lip width, lip height), centred on the lips → gray 88×88
→ fill missing frames, trim still frames (motion > 0.35 × max), resample to T = 24 frames
→ ResNet-18 (ImageNet, conv1 averaged to 1 channel, fc removed) per frame → 512-d
→ [optional] subtract the clip's mean feature ("centering")
→ 2-layer BiLSTM (256 per direction, dropout 0.4) → mean over time → Linear
→ softmax; speak if confidence ≥ 0.6; alarm for emergency phrases
```

### 20.2 Structure

`legacy/configs/config.yaml` (vocabularies, paths, hyper-parameters), `legacy/src/` (`preprocess.py`,
`dataset.py`, `model.py`, `train.py`, `evaluate.py`, `record.py`, `infer.py`, `tts.py`, `config.py`),
`legacy/backend/main.py` (FastAPI + **WebSocket** `/ws`, plus `/health`, `/metrics`, `/results/…`,
`/test-clips…`), `legacy/frontend/` (React: Live tab and Evaluation tab, alarm sound),
`run_demo.bat`/`run_demo.sh`. CPU-only, Python 3.10–3.12, `mediapipe==0.10.21`, `numpy<2`, plus pandas,
pyyaml, tqdm, pyttsx3, matplotlib, scikit-learn.

### 20.3 Data

**MIRACL-VC1** (Kaggle `apoorvwatsky/miraclvc1`): 15 speakers × 10 phrases × 10 repetitions = 1,500 clips,
640×480, 6–27 frames per clip (median 12, ≈ 15 fps). Phrases: Stop navigation, Excuse me, I am sorry, Thank
you, Good bye, I love this game, Nice to meet you, You are welcome, How are you, Have a good time.
Speaker-independent split (seed 42): test = F09, F10, M07; val = F08, M08; train = the other 10; reps 9–10
of training speakers = "seen-speaker" test. Planned own phrases (never trained): I need water, Call for
help, I'm in pain, Yes, No, Thank you, I need the bathroom, Call someone, I'm cold, Stop.

### 20.4 Results (unseen speakers)

| Classes | Centered | Test acc | 95 % CI | Chance | Seen-speaker acc |
|---|---|---|---|---|---|
| 10 (all) | no | **0.320** | 0.27–0.38 | 0.10 | – |
| 4 | no | 0.458 | 0.37–0.55 | 0.25 | 0.887 |
| 3 | yes | **0.667** | 0.57–0.76 | 0.33 | **0.983** |
| 2 | no | 0.550 | 0.43–0.67 | 0.50 | – |

The real Stage A/B training was **never fully run** (≈ 10 min/epoch on CPU); only the frozen-feature demo
models existed. The huge seen/unseen gap shows **it memorised faces, not lip movements**. Extrapolated to
15–20 phrases: ≈ 20–25 %.

### 20.5 Why it failed → what Generation 2 does instead

| Generation 1 problem | Generation 2 answer |
|---|---|
| Frozen ImageNet features (appearance, not motion); no 3D temporal front end | Lip-reading-trained Conv3D+ResNet-18 + Conformer (Auto-AVSR), trained on thousands of speakers |
| Only 10 training speakers | No in-house training needed |
| Closed set, no "silence/unknown" class → could speak random phrases / false alarms | Open-vocabulary sentences; the user always sees and can correct the text; no automatic alarms |
| Crop size tied to lip width (cancels the spread/round cue); no smoothing; no alignment | Upstream: landmark smoothing + similarity alignment to a mean face + fixed 96→88 crop |
| Three different frame rates; fixed T = 24 resampling loses duration | Everything normalised to 25 fps; duration kept |
| Recorder mirrored frames, browser didn't | Neither mirrors (only the CSS preview) |
| Uncalibrated confidence (52.7 % right at ≥ 0.6) | n-best + LLM + user choice via chips |
| No language knowledge | Subword LM in beam search + LLM with conversation context |

---

## 21. Team process, branches and history

### 21.1 Ownership (`docs/workflow.md`)

| Role | Owns | Branches |
|---|---|---|
| **A** | `engine/`, `backend/` | `feat/engine`, `feat/backend` |
| **B** | `eval/` | `feat/eval` |
| **C** | `frontend/` | `feat/frontend` |
| everyone | `docs/` | — (`docs/api.md` changes must be announced) |

### 21.2 Phases

- **Phase 0** — agree on `docs/api.md`; run the mock so the frontend can start immediately.
- **Phase 1 (parallel)** — A: Auto-AVSR setup + `transcribe()`; B: `record.py` first, then `wer.py`,
  `correct.py`; C: webcam, recording, chat, Listen against the mock.
  *Handoff 1*: everyone records the 30 sentences. *Handoff 2*: B computes raw WER.
- **Phase 2** — A wires the real endpoint; B measures raw vs corrected WER; C switches to the real backend.
  *Handoff 3*: full end-to-end test together.
- **Phase 3 (experiments, branches `exp/<name>` created from `main` when work starts)** — fine-tune
  Auto-AVSR on our clips; automatic speech start/stop; "Approach 3" (frozen Auto-AVSR front end + our
  BiLSTM + self-attention + CTC head on GRID + our clips); polish.

### 21.3 Rules

1. `main` must always run (mock backend + frontend build).
2. Merge only via PR with **one review**.
3. Pull `main` and merge it into your branch before opening a PR.
4. Small, focused PRs.
5. Announce any `docs/api.md` change.
6. Never commit data, clips, model weights or `.env`.

### 21.4 Repository facts

- Remote: `https://github.com/ritikaaramani/Vocasight.git` (`origin`).
- Branches: `main`, `feat/engine`, `feat/backend`, `feat/eval`, `feat/frontend` (all merged into `main`).
- Tag: `v1-prototype`.

### 21.5 Commit timeline

| Date | Commit | What |
|---|---|---|
| 2026-11-28 | `0bb2ab8` | Generation 1 prototype |
| 2026-11-30 | `db224c0` | Move prototype into `legacy/` |
| 2026-11-30 | `8884e13` | New skeleton: README, docs (API contract, workflow), gitignore |
| 2026-11-30 | `036574c`, `cae7b97`, `87c8b78`, `51db6b6` | Stubs: engine, eval (sentences, recorder, WER, correct stub), backend mock + real, frontend |
| 2026-11-30 | `f16e082` | Keep only the 4 team branches |
| 2026-12-01 | `845f91a`, `f102417` | Engine: real `transcribe()` with n-best; setup pins, downloads, timings |
| 2026-12-01 | `40e9b1f` | API: add `nbest` and 422 `no_face` |
| 2026-12-01 | `6e4436f` | **PR #1** merged (`feat/engine`) |
| 2026-12-01 | `1b67c52`, `d3aa3f9`, `3e21e96` | Backend serves the real engine; mock returns nbest; LLM correction with Groq |
| 2026-12-01 | `1861f39` | **PR #2** merged (`feat/backend`) |
| 2026-12-01 | `2d1f7a7`, `993a7e5`, `2693912`, `fe95d5a` | Frontend: API client; lip-reading chat UI; remove TTS; lavender glass theme |
| 2026-12-01 | `8a984c7` | **PR #3** merged (`feat/frontend`) |
| 2026-12-01 | `e999566` | README updated for the finished app |

---

## 22. Known issues, inconsistencies and gotchas

**Product / model**

1. **LLM correction is unreliable**: empty replies, quick 429 rate limits (both fall back to the raw guess),
   and history copying (wrong sentence shown; fix via chips). See §12.9.
2. **No WER on our own data yet** — the evaluation hasn't been run (§15.3).
3. **Zero-shot model** on webcam / possibly silent speech; expect worse than the 19.1 % benchmark.
4. **One request at a time** on the GPU; a second user waits.
5. **Multiple faces**: upstream's "largest face" selection is effectively "last detected face". Keep one person in frame.

**Code / docs inconsistencies found while writing this handbook**

6. The UI tagline says **"Lip reading → text → speech"** and the `index.html` description says
   "…to text and speech", but text-to-speech was removed. Both should drop "speech".
7. `docs/api.md` says `time_taken` is "model inference only"; in fact it also includes face detection,
   cropping and (when needed) fps conversion inside the engine — everything in `engine.transcribe` except model loading.
8. `/health` returns `mock: false` even if the real model **failed to load**, so the pill can say
   "Lip-reading model online" while `/transcribe` returns 503. A `model_loaded` field would fix this
   (an API change — announce it).
9. `jiwer` is listed in `eval/requirements.txt` but was **not installed** in `~/.venvs/vocasight`; install it
   before `wer.py`.
10. `backend/requirements.txt` pulls `opencv-python>=4.9` via the eval requirements, which can undo the
    4.11 pin the engine needs. Re-pin and run `pip check` after installing.
11. `eval/record.py`: re-recording a sentence (e.g. with `--start`) overwrites the mp4 but **appends a
    duplicate CSV row**; `wer.py` would then evaluate the clip twice.
12. `python backend/main.py` binds **0.0.0.0** (LAN-visible) while `run_backend.ps1` binds **127.0.0.1**.
13. In `MyMessage`, chips use their label text as the React `key`. Labels are normally unique (the n-best
    list is deduplicated), but if two chips ever had the same label React would warn about duplicate keys.
14. FastAPI's own 422 (e.g. missing `video` field) uses `{"detail": …}`, not our error shape; the frontend shows a generic error.

**Tooling**

15. `npm audit` reports vite/esbuild advisories for the **dev server**; fixing needs a major Vite upgrade.
16. Google Fonts and the browser speech service need internet.

---

## 23. Security, privacy and licensing

- **Video never persists on the server**: uploads go into a `TemporaryDirectory` that is deleted after each
  request; the engine's own temp file is deleted in `finally`.
- **Text does leave the machine** when the LLM is on: the n-best guesses and the last 5 chat lines are sent to Groq.
  The Listen feature sends microphone audio to the browser vendor's speech service.
- **Face videos are biometric data.** Evaluation clips stay on the shared Drive, never in git. Get consent
  from every speaker, especially before using frames in figures or the paper.
- **Secrets**: `.env` (contains `LLM_API_KEY`) is gitignored — keep it that way; never paste the key in
  issues, PRs or chats. A local `.env` exists on the dev machine.
- **CORS is wide open** (`*`) and there's no auth: fine on localhost, not for a public deployment.
- **Licence of the model code/weights**: the upstream repo states the code "can only be used for comparative
  or benchmarking purposes" and **non-commercial** use only (see its `LICENSE`; copyright Pingchuan Ma /
  Imperial College London; individual files carry Apache 2.0 headers). VocaSight as a research/course
  project is fine; any commercial use is not.
- Lip reading has a surveillance dual-use concern; this system needs a cooperative, frontal user at arm's length.

---

## 24. Future work

From `docs/workflow.md` Phase 3, the Generation 1 analysis and the known issues:

- **Measure first**: record the 90 clips, run `wer.py --corrected`, add oracle WER / CER / CIs, run the
  history and n-best-size ablations.
- **Fine-tune Auto-AVSR** on our (and/or silent-speech) clips; compare against zero-shot.
- **Automatic start/stop** (visual speech activity detection) instead of buttons.
- **Approach 3**: frozen Auto-AVSR front end + our BiLSTM + self-attention + CTC head, trained on GRID + our clips.
- **Safer LLM**: constrain output to be close to an n-best guess, reject verbatim history copies, pass the
  beam scores, try a local LLM (no network, better privacy).
- **Speed**: GPU face detection, tracking instead of per-frame detection, smaller beam, streaming decode.
- **Per-user enrolment / personalisation** (Generation 1 showed seen-speaker accuracy is far higher).
- **Fix §22 items 6–11** (tagline, `time_taken` docs, `model_loaded` in `/health`, requirements, CSV duplicates).
- Larger, more diverse evaluation (more speakers, lighting, distance, voiced vs silent).

---

## 25. FAQ

**Do I need a GPU to work on the project?**
Only for the real backend. Frontend work and UI testing use the mock (§16.1). The real model also runs on
CPU, just much slower.

**Why two Python environments?**
The ML stack needs Python 3.10 with old pins (torchvision 0.22, mediapipe 0.10.21, numpy < 2). Keeping it in
`~/.venvs/vocasight` stops it from breaking other tools and keeps the repo light.

**Why do we convert everything to 25 fps?**
The model was trained on 25 fps video. Webcams give ~15 fps or a variable rate; feeding that directly would
make speech look faster/slower than it is.

**Why 5 guesses and not 1?**
Visemes make lip reading ambiguous; the right sentence is often the 2nd–5th guess. The LLM and the user
(via chips) can only pick it if we keep it.

**What happens if Groq is down or I have no key?**
Nothing breaks: `corrected` equals the best raw guess and the frontend formats it as a sentence.

**Why was text-to-speech removed?**
So the output is always visible text the user can check and correct before it "speaks" for them, and to
keep the product honest about uncertainty.

**Can two people use one backend at once?**
Yes, but requests are processed one after another (GPU lock), so the second waits.

**Where are the recorded clips?**
On the team's shared Drive. Never in git.

**Why is the camera preview mirrored but the recording not?**
A mirror feels natural to the user, but the model (and the training data) expect the real orientation.
Generation 1 had a bug where recordings were mirrored and live input wasn't.

**I changed `frontend/.env` and nothing happened.**
Vite reads `.env` at startup — restart `npm run dev`.

**How do I add a new error code?**
Update `docs/api.md` (announce it), implement it in **both** `backend/main.py` and (if relevant)
`backend/mock_main.py`, and add a friendly `[title, hint]` to `ERRORS` in `App.jsx`.

**How do I switch the LLM model?**
Set `LLM_MODEL=<groq model id>` in the repo-root `.env` and restart the backend. Re-run `eval/test_correct.py`.

---

## 26. References

| Topic | Reference |
|---|---|
| Deployed model | Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, Pantic — *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*, ICASSP 2023 |
| Upstream repo | `github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages`; Ma, Petridis, Pantic — *Visual Speech Recognition for Multiple Languages in the Wild*, Nature Machine Intelligence 2022 |
| Dataset of the model | Afouras, Chung, Zisserman — *LRS3-TED*, 2018 |
| Encoder | Gulati et al. — *Conformer*, Interspeech 2020 |
| Decoding | Watanabe et al. — *Hybrid CTC/Attention Architecture for End-to-End Speech Recognition*, IEEE JSTSP 2017; ESPnet, Interspeech 2018 |
| Early sentence lip reading | Assael et al. — *LipNet*, 2016 |
| Word-level lip reading | Chung & Zisserman — *Lip Reading in the Wild*, ACCV 2016; Martinez et al. — *Lipreading using Temporal Convolutional Networks*, ICASSP 2020 |
| Generation 1 data | Rekik, Ben-Hamadou, Mahdi — *MIRACL-VC1*, 2014 |
| Face detection | Lugaresi et al. — *MediaPipe*, 2019; Bazarevsky et al. — *BlazeFace*, 2019 |
| LLM | OpenAI `gpt-oss-20b` (open weights, 2025), served by Groq |
| Metric | `jiwer` Python library |
| Frameworks | FastAPI, Uvicorn, React 18, Vite 5, lucide-react |

(For the paper, verify author lists and table numbers against the originals; see `docs/research_paper_notes.md`.)

---

## 27. Appendices: cheat sheets

### 27.1 Command cheat sheet

```powershell
# Mock backend (any Python ≥ 3.10 with fastapi/uvicorn/python-multipart)
python backend/mock_main.py

# Real backend
.\run_backend.ps1                         # -Port 8001  -BindHost 0.0.0.0  -Reload
# or, in the vocasight env from the repo root:
python -m uvicorn backend.main:app --port 8000

# Frontend
cd frontend; npm install; npm run dev     # npm run build / npm run preview

# Activate the ML env
& "$HOME\.venvs\vocasight\Scripts\activate"

# Tests
python engine/test_transcribe.py
python eval/test_correct.py
python eval/correct.py "can i half some wader" "can i have some water"   # one-off correction

# Data + evaluation
python eval/record.py --speaker <name> [--start N] [--camera 1]
python eval/wer.py [--corrected]

# Manual conversion like the backend does
ffmpeg -y -i in.webm -r 25 -an -c:v libx264 -pix_fmt yuv420p out.mp4
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 out.mp4
```

### 27.2 Numbers cheat sheet

| Thing | Number |
|---|---|
| Model / LM size | ≈ 1.0 GB / ≈ 215 MB |
| Vocabulary | 5,049 tokens (unigram 5000 + blank + eos) |
| Encoder / decoder | 12 Conformer layers (768-d, 12 heads) / 6 Transformer layers |
| LM | 16-layer Transformer, 512-d, 8 heads |
| Beam / CTC / LM weight | 40 / 0.1 / 0.3 |
| Mouth crop | 96×96 → center 88×88, gray, mean 0.421, std 0.165 |
| Landmark smoothing window | up to ±6 frames |
| Frame rate | 25 fps |
| n-best | 5 |
| Clip limits | 0.5 – 15 s (auto-stop 14.5 s) |
| LLM | `openai/gpt-oss-20b`, T = 0, seed 0, 512 tokens, 3 s deadline, 5 history lines, reject if > longest guess + 2 words |
| Timeouts | frontend 60 s, health 3 s every 10 s |
| Per-clip latency | ≈ 5.7 s engine (RTX 4050), ≈ 8 s end-to-end |
| GPU memory | ≈ 1.2 GB |
| Eval corpus | 30 sentences × 3 speakers = 90 clips (planned) |
| Gen 1 best | 66.7 % (3 phrases, unseen), 32 % (10 phrases) |

### 27.3 File → owner → "touch this when…"

| File | Owner | Change it when you want to… |
|---|---|---|
| `engine/transcribe.py` | A | change n-best size, model, decoding, fps handling |
| `backend/main.py` | A | change limits, errors, concurrency, logging |
| `backend/mock_main.py` | A | keep the mock in step with the contract |
| `docs/api.md` | all (announce!) | change the request/response/error shapes |
| `eval/correct.py` | B | change the LLM, prompt, deadline, cleaning rules |
| `eval/wer.py`, `eval/record.py`, `eval/sentences.txt` | B | change evaluation or data collection |
| `frontend/src/App.jsx` | C | change UI behaviour, messages, limits |
| `frontend/src/api.js` | C | change how the backend is called |
| `frontend/src/styles.css` | C | change the look |
| `engine/README.md` | A | change setup steps or pins |
| `docs/PROJECT_HANDBOOK.md` | all | anything above changed — keep this file true |
