# VocaSight — Research Paper Source Notes

*Everything needed to write a research paper about VocaSight: problem, related work, system design,
both model generations, implementation details, evaluation protocol, results that exist, results that
still have to be measured, limitations, and a suggested paper outline.*

Compiled 2026-12-01 from the repository at commit `e999566` (`main`). Every number below says where it
comes from. Items marked **[TO MEASURE]** do not exist yet and must be produced before submission;
items marked **[VERIFY]** are facts about third-party work that should be checked against the original
paper before citing.

---

## 0. One-paragraph summary (draft abstract material)

VocaSight is a webcam-based visual speech recognition (VSR, "lip reading") system that turns a sentence
mouthed in front of an ordinary laptop camera into text, and presents it in a two-party chat interface
for people who cannot (or prefer not to) use their voice. The project went through two generations.
**Generation 1** was a closed-vocabulary phrase classifier (frozen ImageNet ResNet-18 + BiLSTM over
88×88 MediaPipe mouth crops) trained on MIRACL-VC1; it reached 98.3% on seen speakers but only 32–67%
on unseen speakers (10 to 3 phrases), and an error analysis traced the failure to appearance-based
features, 10 training speakers, and pipeline inconsistencies. **Generation 2** replaces the classifier
with an open-vocabulary, sentence-level, pretrained Auto-AVSR visual-only model (Conformer encoder,
hybrid CTC/attention decoding, LRS3 benchmark WER 19.1%) with a subword language model and beam search
(beam 40), extended to return a 5-best hypothesis list. A large language model (Groq-hosted
`openai/gpt-oss-20b`) then re-ranks or minimally repairs the n-best list using the last five chat turns,
targeting viseme confusions (p/b/m, f/v, t/d/n, …), under a hard 3-second deadline with graceful fallback.
The user can override the output with "Did you mean" chips built from the n-best list. The full pipeline
runs on a consumer laptop GPU (RTX 4050, 6 GB) at ≈5.7 s model time per 3-second clip. The evaluation
protocol measures raw and LLM-corrected word error rate (WER) on a 30-sentence everyday-conversation
corpus recorded by the team.

---

## 1. Problem statement and motivation

- **Task.** Silent / visual-only speech recognition: input is a short video of a single speaker's face,
  output is the spoken sentence as text. No audio is used for recognition.
- **Target users.** People who can articulate but not vocalise (e.g. after laryngectomy, tracheostomy,
  vocal-cord paralysis, during intubation recovery), people in very noisy or silence-required
  environments, and speech-impaired users communicating with a hearing partner.
- **Interaction model.** A *two-party conversation*: user A mouths a sentence → it appears as text in a
  chat; user B (hearing, speaking) replies by voice → the browser's speech recognizer adds B's reply to
  the same chat. The app deliberately never synthesises a voice (text-to-speech was removed in
  commit `2693912`), so the output is always visible text the user can verify and correct.
- **Why this is hard.**
  1. *Visemes vs. phonemes:* many phonemes share the same visible mouth shape ({p, b, m}, {f, v},
     {t, d, n, s, z, k, g}, {sh, ch, j}), so visual speech is inherently ambiguous.
  2. *Speaker variability:* lip shape, facial hair, teeth, speaking style.
  3. *Capture conditions:* consumer webcams, variable frame rate (often ~15 fps, VFR), lighting,
     head pose, distance.
  4. *Open vocabulary:* real conversation is not a fixed phrase list.
- **Research questions the project can answer.**
  - RQ1: How well does a state-of-the-art pretrained VSR model (trained on TED-talk video, LRS3)
    transfer to casual webcam recordings of everyday sentences by non-native/unseen speakers?
  - RQ2: Does LLM-based post-correction over the n-best list with conversational context reduce WER,
    and by how much?
  - RQ3: Why did a closed-set frozen-feature classifier fail to generalise across speakers, and what
    does that teach about lip-reading system design? (Generation 1 → Generation 2 ablation story.)
  - RQ4: Is the end-to-end latency acceptable for conversation on consumer hardware?

---

## 2. Related work (to cite)

| Area | Work | Relevance |
|---|---|---|
| Sentence-level VSR | Assael et al., *LipNet* (2016), GRID corpus | First end-to-end sentence lip reader (3D-CNN + BiGRU + CTC). |
| Word-level VSR / pretraining | Chung & Zisserman, *Lip Reading in the Wild* (LRW, ACCV 2016) | 500-word, ~1000-speaker dataset; standard front-end pretraining. |
| Front end | Stafylakis & Tzimiropoulos (2017); Martinez et al., *Lipreading using Temporal Convolutional Networks* (ICASSP 2020) | 3D conv (5×7×7) + ResNet-18 visual front end — the design Generation 1 lacked. |
| Large-scale VSR datasets | Afouras, Chung, Zisserman, *LRS3-TED* (2018); Chung et al., LRS2 | LRS3 is the training/benchmark set of the model we deploy. |
| Multilingual / in-the-wild VSR | Ma, Petridis, Pantic, *Visual Speech Recognition for Multiple Languages in the Wild* (Nature Machine Intelligence, 2022) | Source repo `mpc001/Visual_Speech_Recognition_for_Multiple_Languages`. |
| Our deployed model | Ma, Haliassos, Fernandez-Lopez, Chen, Petridis, Pantic, *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels* (ICASSP 2023) | `LRS3_V_WER19.1` checkpoint; trained with automatically transcribed unlabelled data. **[VERIFY exact author list]** |
| Decoding | Watanabe et al., *Hybrid CTC/Attention Architecture for End-to-End Speech Recognition* (IEEE JSTSP 2017); ESPnet (Interspeech 2018) | CTC weight 0.1 + attention + LM shallow fusion. |
| Encoder | Gulati et al., *Conformer* (Interspeech 2020) | Auto-AVSR encoder. **[VERIFY]** |
| Phrase-level datasets | Rekik, Ben-Hamadou, Mahdi, *MIRACL-VC1* (2014) | Generation-1 training data: 15 speakers × 10 phrases × 10 reps. |
| Face/landmarks | Lugaresi et al., *MediaPipe* (2019); Bazarevsky et al., *BlazeFace* (2019); Kartynnik et al., Face Mesh | Detector used in both generations. |
| Visemes | Fisher (1968); Bear & Harvey on viseme classes | Theoretical basis for the correction prompt. |
| LLM post-correction of ASR | Generative error correction for ASR (e.g. Chen et al., *HyPoradise*, NeurIPS 2023; Ma et al. n-best LLM rescoring) | Our correction step is n-best generative error correction applied to VSR. **[VERIFY citations]** |
| LLM | OpenAI, *gpt-oss* open-weight models (2025) | `openai/gpt-oss-20b`, served by Groq. |
| Metric | Word error rate; `jiwer` library | Evaluation. |

---

## 3. System overview (Generation 2, the final system)

```
Browser (React, Vite)                       Backend (FastAPI, Python 3.10, CUDA)
────────────────────                        ─────────────────────────────────────────────────────
getUserMedia 640×480 @ ideal 30 fps
MediaRecorder → webm (vp9/vp8) clip   ──►  POST /transcribe (multipart: video, history JSON)
  max 15 s (auto-stop 14.5 s), min 0.5 s     │
  + last 5 chat sentences as history          ├─ ffmpeg: re-encode → 25 fps H.264 mp4, audio dropped
                                              ├─ ffprobe: duration check 0.5–15 s
                                              ├─ engine.transcribe (serialised by a lock, 1 GPU)
                                              │    ├─ MediaPipe face detection + landmarks
                                              │    ├─ mouth ROI crop/alignment (upstream pipeline)
                                              │    ├─ Auto-AVSR visual encoder (LRS3_V_WER19.1)
                                              │    └─ beam search (beam 40, CTC 0.1, LM 0.3) → 5-best
                                              └─ eval.correct (LLM, 3 s hard deadline)
                                                   └─ pick / minimally repair one of the 5 guesses
chat bubble: corrected sentence,        ◄──  {raw, nbest[≤5], corrected, time_taken}
"lip-read: <raw>", Did-you-mean chips,
model time + total time
"Listen": Web Speech API (en-US) → other person's reply added to chat
```

### 3.1 Components and code locations

| Component | File | Role |
|---|---|---|
| VSR engine | `engine/transcribe.py` | Loads Auto-AVSR once, fps normalisation, n-best decoding, typed errors. |
| API (real) | `backend/main.py` | FastAPI app, upload → ffmpeg → engine → LLM, error contract. |
| API (mock) | `backend/mock_main.py` | Same contract, canned answers, no ML — lets the UI be built without a GPU. |
| LLM correction | `eval/correct.py` | Prompt, Groq provider, deadline, output sanitising, fallbacks. |
| Data collection | `eval/record.py` | OpenCV recorder producing fixed 25 fps clips + transcripts. |
| Evaluation | `eval/wer.py` | Per-speaker and overall WER, raw and corrected. |
| Prompt sentences | `eval/sentences.txt` | 30 everyday sentences. |
| LLM test suite | `eval/test_correct.py` | 8 live cases + 3 fallback cases. |
| Engine smoke test | `engine/test_transcribe.py` | 3 real ~15 fps webcam clips. |
| UI | `frontend/src/App.jsx`, `frontend/src/api.js` | Recording, chat, chips, Listen, status, errors. |
| API contract | `docs/api.md` | Request/response/error schema. |
| Generation 1 | `legacy/` (tag `v1-prototype`) | Frozen-ResNet + BiLSTM prototype and its analysis (`legacy/ANALYSIS.md`). |

---

## 4. The recognition model (Generation 2)

### 4.1 Pretrained model

- **Checkpoint:** `LRS3_V_WER19.1` (visual-only, ~940 MB) from the Model Zoo of
  `mpc001/Visual_Speech_Recognition_for_Multiple_Languages` ("AutoAVSR models → LRS3").
  Google Drive ID `1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6`.
- **Language model:** `lm_en_subword` (~200 MB), Drive ID `1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv`.
  English subword (SentencePiece-style, `▁` word-boundary marker) LM used with shallow fusion.
- **Reported benchmark:** 19.1% WER on the LRS3 test set (visual-only), per the checkpoint name and
  Model Zoo. **[VERIFY against Auto-AVSR paper table]**
- **Architecture (from upstream, [VERIFY]):** 3D-conv + ResNet-18 visual front end → Conformer encoder →
  Transformer decoder, trained with joint CTC/attention loss; ESPnet-style batch beam search.
- **Upstream preprocessing (applied unchanged):** MediaPipe face detector → landmarks → mouth ROI
  aligned to a reference face, grayscale, cropped (96×96 then 88×88 centre crop), normalised.
  **[VERIFY crop sizes in `pipelines/data/transforms.py`]**
- **No fine-tuning.** The model is used zero-shot on our recordings. This is a deliberate design
  decision for a short project and a key point for the discussion (domain shift: TED talks → webcam).

### 4.2 Decoding configuration (`configs/LRS3_V_WER19.1.ini`)

| Parameter | Value |
|---|---|
| Input / model frame rate | 25 fps / 25 fps (speed rate 1.0) |
| Beam size | 40 |
| CTC weight | 0.1 |
| LM weight | 0.3 |
| Length penalty | 0.0 |
| max/min length ratio | 0.0 / 0.0 |
| Detector | MediaPipe |
| Device | `cuda:0` if available, else CPU |

### 4.3 Our modifications (engineering contributions)

1. **N-best extraction without forking upstream.** Upstream `AVSR.infer()` keeps only the top
   hypothesis (`[:1]`). We subclass it (`NBestAVSR.infer_nbest`) and walk the full list returned by
   `BatchBeamSearch` (already score-sorted), convert each with ESPnet's `parse_hypothesis`, replace `▁`
   with spaces, strip `<eos>`, and **deduplicate by surface text** (different subword sequences can spell
   the same words). Up to N = 5 distinct hypotheses are returned, best first; `raw == nbest[0]`.
   Output is lowercase without punctuation. The `third_party/` checkout is unmodified.
2. **Frame-rate normalisation.** The model expects 25 fps; webcam clips were measured at ~15 fps and
   browser MediaRecorder output is often variable-frame-rate. The engine probes `avg_frame_rate` and
   `r_frame_rate` with ffprobe (taking the minimum when they disagree, i.e. VFR) and re-encodes to
   25 fps H.264 `yuv420p` without audio when needed. The backend always re-encodes uploads
   (`ffmpeg -r 25 -an -c:v libx264 -pix_fmt yuv420p`).
3. **Load once, serve many.** Model + LM are loaded once at server startup (FastAPI lifespan,
   `functools.lru_cache` + lock); importing the engine never imports torch. Inference is serialised with
   a `threading.Lock` because there is one GPU model.
4. **Typed failure modes.** `FaceNotFoundError` (upstream assertion "Cannot detect any frames"),
   `ModelNotReadyError` (missing weights/deps/ffmpeg → HTTP 503), `ValueError` (ffmpeg failure → 422).
5. **Windows robustness.** Upstream reads the token list with bare `open()` (cp1252 on Windows →
   `UnicodeDecodeError`); we inject a UTF-8 `open` into that module instead of requiring `PYTHONUTF8`.
6. **Dependency pins found necessary** (reproducibility detail worth a footnote):
   Python 3.10; `torch==2.7.1`, `torchvision==0.22.1` (newer torchvision removed
   `torchvision.io.read_video`); `mediapipe==0.10.21` (≥0.10.30 removed `mp.solutions.face_detection`);
   `opencv-python==4.11.0.86` (numpy<2 compatibility); ffmpeg on PATH.

### 4.4 Measured timings (engine/README.md, verified run 2026-11-30)

Hardware: **NVIDIA RTX 4050 Laptop GPU, 6 GB, CUDA**. Clip: 3.1 s, 77 frames at 25 fps.

| Stage | Time |
|---|---|
| Cold `infer.py` run (everything) | ≈21.7 s |
| Python imports (torch, mediapipe, …) — once | ≈6.2 s |
| Model + LM load to GPU — once | ≈4.5 s |
| MediaPipe landmarks (77/77 frames with face) | ≈2.1 s |
| Mouth crop + video load | ≈1.4 s |
| Beam-search decode (beam 40, with LM) | ≈2.1 s (2.5 s first call) |
| **Per-clip inference, model already loaded** | **≈5.7 s** |

- GPU memory for model + LM: ≈1.2 GB.
- Landmark detection and cropping are CPU-bound and take ≈60% of per-clip time → obvious optimisation
  target (GPU face detection, frame subsampling for detection, tracking instead of per-frame detection).
- README reports "about 6 s on a laptop GPU" per clip; UI tells the user "usually about 8 s" total
  (includes upload, ffmpeg, LLM). CPU-only is "much slower" **[TO MEASURE: CPU timing]**.
- Example verified output: clip of the sentence "how are you doing today" →
  `hyp: HOW ARE YOU DOING TODAY` (exact match).

---

## 5. LLM post-correction (`eval/correct.py`)

### 5.1 Idea

Beam search already explores visually equivalent alternatives (e.g. "can i half some wader" vs
"can i have some water"). The LM inside the VSR decoder only sees the current sentence. An instruction-
tuned LLM given **(a)** the ranked n-best list and **(b)** the recent conversation can pick the
hypothesis that makes sense in context, or minimally repair the best one by swapping look-alike sounds.
This is *generative error correction over n-best* adapted to lip reading, with a viseme-aware prompt.

### 5.2 Prompt (verbatim system prompt)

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

User message format:
```
Recent conversation (oldest first):
- <up to 5 previous chat sentences, both parties>      (or "(no previous messages)")

Lip-reading guesses (best first):
1. <nbest[0]>
2. <nbest[1]>
...
```

### 5.3 Configuration

| Setting | Value | Reason |
|---|---|---|
| Provider | Groq (OpenAI-compatible chat completions, `groq` SDK, tested 1.7.0) | Low latency inference. |
| Model | `openai/gpt-oss-20b` (overridable via `LLM_MODEL`) | Fast production model on Groq; Llama 3.x models there were retired 2026-08-16. |
| temperature / seed | 0 / 0 | Determinism for evaluation. |
| `reasoning_effort` | `low` | gpt-oss is a reasoning model; keep it fast. |
| `max_completion_tokens` | 512 (includes hidden reasoning tokens) | |
| `include_reasoning` | false | |
| SDK retries | 0 | One attempt must fit the budget. |
| **Hard deadline** | **3.0 s wall clock** (thread pool `result(timeout=3)`) | SDK timeout is per network phase, not total. |
| History window | last 5 non-empty messages | |

### 5.4 Safety / fallback design (never break the pipeline)

`correct()` returns `nbest[0]` unchanged when: no API key; timeout; any exception (network, HTTP 429
rate limit, auth); empty reply; or the reply fails a sanity check. Sanitising: take first non-empty
line, strip quotes and leading list numbering ("2. …"), and **reject replies longer than the longest
guess + 2 words** (guards against the LLM answering the user instead of correcting). Empty n-best →
empty string. In the UI, when `corrected == raw` (fallback), the frontend itself sentence-cases the raw
guess and adds "?" if it starts with a question word, else ".".

### 5.5 LLM unit test suite (`eval/test_correct.py`)

Pass = normalised output equals expected AND sentence case AND ends with . ? or !

| # | n-best (best first) | History | Expected | What it tests |
|---|---|---|---|---|
| 1 | wine / water | "You look thirsty" | I would like a glass of water. | Context overrides rank 1 |
| 2 | water / wine | "Dinner is ready. We have red or white with the steak." | I would like a glass of wine. | Same pair, opposite context |
| 3 | can i half some wader / … have some wader / … half some water | — | Can I have some water? | Repair beyond any single guess (f/v, t/d) |
| 4 | see you tomorrow mourning / … morning | "Have a good night!" | See you tomorrow morning. | Homophone choice |
| 5 | mass me the ben / pass me the ben / mass me the pen | "Can you sign this form for me?" | Pass me the pen. | p/b/m viseme class, combine guesses |
| 6 | i drive a fan to work / … van … | "How do you get to the office?" | I drive a van to work. | f/v |
| 7 | how are you doing today / … | — | How are you doing today? | Don't break a correct input |
| 8 | can you call my mother please / … brother … | "I don't feel well." | Can you call my mother please? | Keep rank 1 when context is neutral |
| F1 | no key | | returns nbest[0] | fallback |
| F2 | invalid key | | returns nbest[0] within 3.5 s | fallback |
| F3 | empty n-best | | "" | edge case |

**[TO MEASURE]** Record and report: pass rate (x/8), mean/min/max latency (the script prints these).

### 5.6 Known failure modes (observed, README "Known issues")

1. **Empty replies** from the reasoning model (all tokens spent on hidden reasoning) → fallback.
2. **Free-tier rate limiting** (HTTP 429) appears quickly → fallback.
3. **History copying:** the LLM sometimes returns a sentence from the chat history instead of correcting
   the new clip. The wrong sentence is shown; the user can recover via the "Did you mean" chips.
   This is a context-over-trust failure worth discussing (and a candidate fix: reject outputs that
   exactly match a history line but match no guess closely, or constrain to edit distance from n-best).

---

## 6. Human-in-the-loop UI (frontend)

- **Stack:** React 18.3, Vite 5.4, lucide-react icons; Chrome/Edge required (MediaRecorder +
  Web Speech API `SpeechRecognition`, `en-US`, interim results).
- **Recording:** push-to-record (Record/Stop). Camera requested at 640×480, ideal 30 fps, no audio.
  Codec preference: webm vp9 → vp8 → webm → mp4. Auto-stop at 14.5 s (backend limit 15.0 s measured
  after conversion; MediaRecorder adds a little on stop). Clips < 0.5 s rejected client-side.
  The stream is **not mirrored** (only the preview is mirrored via CSS) — fixes the legacy mirror bug.
- **Result bubble:** corrected sentence (large), `lip-read: "<raw>"` beneath, model time and total
  round-trip time.
- **"Did you mean" chips:** the LLM sentence plus every n-best guess (sentence-cased), deduplicated
  against what is shown; clicking replaces the sentence. This makes the n-best list directly useful to
  the user and is the recovery path for LLM errors.
- **Conversation context:** the last 5 messages (both parties' text, after any chip edits) are sent as
  `history` with each clip, so user corrections feed back into future LLM context.
- **Listen:** partner's speech → text bubble ("Heard").
- **Status pill:** polls `GET /health` every 10 s: "Lip-reading model online" / "Mock backend" /
  "Backend offline".
- **Plain-language error mapping** for every API error code (no_face → "I couldn't see your face. Face
  the camera with your whole face in the frame and light in front of you…", etc.), plus network and
  60 s client timeout.
- **Capture guidance shown to the user:** face the camera; light in front, not behind; arm's length
  (50–70 cm); natural lip movement, one short sentence at a time.

---

## 7. API contract (`docs/api.md`)

`POST /transcribe` (multipart): `video` (file, required), `history` (JSON array of strings, optional).

Response 200:
```json
{"raw": "can i half some wader",
 "nbest": ["can i half some wader", "can i have some wader", "can i half some water",
           "can i have some water", "can i half the wader"],
 "corrected": "Can I have some water?",
 "time_taken": 1.84}
```
`time_taken` = seconds inside `engine.transcribe` (fps conversion if needed, detection, crop, decode;
excludes model load and LLM).

Errors `{"error": {"code", "message"}}`: 400 `empty_video`, 400 `bad_history`, 400 `bad_clip`
(duration ∉ [0.5, 15] s), 422 `bad_video`, 422 `no_face`, 500 `transcribe_failed`,
503 `model_not_ready`. `GET /health` → `{"status": "ok", "mock": bool}`.

---

## 8. Data and evaluation protocol (Generation 2)

### 8.1 Evaluation corpus

- **30 everyday sentences** (`eval/sentences.txt`), designed for assistive/conversational use,
  3–6 words each:

  > how are you doing today · can i have some water · i am feeling very tired · what time is it now ·
  > please call my mother · thank you so much · i need to see a doctor · where is the bathroom ·
  > i would like some tea · can you help me please · see you tomorrow morning ·
  > the weather is nice today · i am hungry · turn off the lights please · let us go for a walk ·
  > what is your name · i do not understand · please speak more slowly · i will be back soon ·
  > open the window please · good morning everyone · how was your day · i love this song ·
  > can we talk later · my head hurts · where are my keys · it is too cold in here ·
  > have a good night · i am very happy today · please close the door

- **Speakers:** the 3 team members (Persons A, B, C), each recording all 30 sentences → planned
  90 clips. None of these speakers is in LRS3, so every test is **speaker-independent** and
  **zero-shot domain transfer**. **[TO MEASURE / REPORT: speaker demographics (gender, accent,
  facial hair, glasses), camera models, lighting, distance; final clip count after redos]**
- **Recording tool (`eval/record.py`):** OpenCV preview with the sentence overlaid (overlay only on the
  preview; saved frames are clean); SPACE start/stop, R redo, N skip, Q quit. Output is a
  **fixed 25 fps** mp4 regardless of the camera's real rate: on each 40 ms tick the latest frame is
  written (duplicating or dropping frames). Frames are **not mirrored**. Writes
  `data/clips/<speaker>/<idx>.mp4` + `transcripts.csv` (`idx,file,text`). Data stays on a shared drive,
  never in git (privacy: these are face videos).
- **Speaking mode:** the UI tips say "speak normally" (natural lip movement), README describes the user
  as "mouthing". **[DECIDE AND REPORT: voiced vs. silent mouthing during recording — this matters
  because LRS3 is voiced speech and silent mouthing has smaller articulation]**. A voiced-vs-silent
  comparison would itself be a good experiment.

### 8.2 Metrics (`eval/wer.py`)

- Text normalisation for both reference and hypothesis: lowercase, keep `[a-z0-9' ]`, collapse spaces.
- **WER** via `jiwer` (≥3.0). Per-clip WER (empty hypothesis → 1.0) and **corpus-level WER** per speaker
  and overall (empty hyp replaced by `<empty>` token so it counts as errors).
- `--corrected`: runs `correct(nbest, history)` per clip, where history is **that speaker's previous
  corrected outputs in recording order** (simulated conversation), and reports corrected WER.
- Output: `results/wer.csv` with columns `speaker, file, ref, raw, time_taken, wer_raw[, corrected,
  wer_corrected]`.

### 8.3 Results table to produce **[TO MEASURE]**

| Speaker | Clips | WER raw (nbest[0]) | WER corrected (LLM) | Oracle WER (best of 5-best) | Sentence accuracy raw / corr. | Mean engine time |
|---|---|---|---|---|---|---|
| A | 30 | | | | | |
| B | 30 | | | | | |
| C | 30 | | | | | |
| **Overall** | 90 | | | | | |

Recommended additional analyses (cheap to add to `wer.py`):
- **Oracle n-best WER** (min WER over the 5 hypotheses): upper bound on what any re-ranker can achieve;
  tells you whether the LLM is limited by the n-best list or by its own choices.
- **CER** (character error rate) via `jiwer.cer`.
- **Sentence-level exact-match accuracy.**
- **Bootstrap 95% CIs** on WER (resample clips), and a **paired test** (Wilcoxon signed-rank on per-clip
  WER, or paired bootstrap) for raw vs corrected — 90 clips is small.
- **Correction outcome breakdown:** fixed (raw wrong → corrected right), broken (raw right → corrected
  wrong), unchanged-correct, unchanged-wrong, changed-but-still-wrong; count history-copying cases.
- **History ablation:** correction with history vs. with empty history (isolates the value of
  conversational context).
- **n ablation:** n-best size 1 (LLM repair only) vs 3 vs 5.
- **LLM fallback rate** (timeouts, 429s, empty replies, sanity rejections) and LLM latency.
- **Error analysis by viseme class:** align ref/hyp words, tally substitutions, check how many fall in
  p/b/m, f/v, t/d/n… groups.
- **Latency distribution:** engine time vs clip duration; end-to-end (UI "total") time.
- **Robustness conditions** (if time permits): lighting (front/dim/back), distance (50/70/100 cm),
  head angle, glasses, voiced vs silent.
- **"Did you mean" usefulness:** how often the correct sentence is among the chips (= oracle hit rate).

> Note: the repository currently contains only 3 smoke-test clips (`data/test/`, original ~15 fps)
> and 2 trial clips (`data/trial/me/`); `results/` does not exist yet, so **no WER numbers have been
> computed at the time of writing.** Do not invent them; run `python eval/wer.py --corrected` once all
> clips are collected.

---

## 9. Generation 1 — the frozen-feature phrase classifier (baseline / negative result)

Kept in `legacy/` and at git tag `v1-prototype` (commit `0bb2ab8`, 2026-11-28). Full analysis in
`legacy/ANALYSIS.md`. This is valuable for the paper as a **baseline and a documented design lesson.**

### 9.1 Pipeline

```
webcam 640×480 ─► JPEG q=0.7 over WebSocket (~15 fps, throttled by server replies)
─► MediaPipe Face Mesh (refine_landmarks=False), 40 lip landmarks (FACEMESH_LIPS)
─► square box, side = 1.6 × max(lip width, lip height), centred on lips, border-replicate pad
─► grayscale, resize to 88×88 (INTER_AREA)
─► fill frames without a face with the last good crop (skip clip if >50% missing)
─► (live push-to-talk) trim still frames: keep motion > 0.35 × max (3-tap smoothed), margin 2, min 8
─► resample to T = 24 frames (np.linspace indices: repeat or drop)
─► normalise with grayscale ImageNet stats (mean 0.449, std 0.226), inside the model
─► ResNet-18 (ImageNet weights; conv1 averaged to 1 channel; fc removed) per frame → 512-d
─► [optional] subtract the clip's mean feature ("centering")
─► 2-layer BiLSTM, hidden 256 per direction, dropout 0.4 → mean over time → dropout → Linear
─► softmax; speak if confidence ≥ 0.6; emergency banner + alarm for emergency phrases
```

### 9.2 Data and split

- **MIRACL-VC1:** 15 speakers (F01, F02, F04–F11, M01, M02, M04, M07, M08), 10 phrases × 10 reps =
  1,500 clips; 640×480 colour, 6–27 frames per clip (median 12, ≈15 fps). Phrases: Stop navigation,
  Excuse me, I am sorry, Thank you, Good bye, I love this game, Nice to meet you, You are welcome,
  How are you, Have a good time. (Its 10 single-word classes were not used.)
- **Speaker-independent split** (seed 42): test = F09, F10, M07 (unseen); val = F08, M08;
  train = remaining 10. Reps 9–10 of training speakers held out as a **"seen-speaker"** test set.
- Planned own assistive phrases (never trained): I need water, Call for help, I'm in pain, Yes, No,
  Thank you, I need the bathroom, Call someone, I'm cold, Stop (emergency: Call for help, Call someone,
  I'm in pain).

### 9.3 Training

- Planned Stage A (end-to-end on MIRACL, AdamW lr 3e-4, wd 0.01, label smoothing 0.1, batch 8,
  25 epochs, patience 6) and Stage B (fine-tune on own phrases, lr 1e-4, CNN frozen first 3 epochs) were
  **never fully run** (≈10 min/epoch on CPU; only a 2-epoch smoke test exists).
- **What was actually demoed:** `--demo-miracl` — ResNet-18 frozen, per-frame features cached (fp16),
  only BiLSTM + head trained (AdamW lr 1e-3, batch 32, 20 epochs, best epoch by val acc then val loss),
  with 3 cached augmented copies per training clip (shift ±4 px, brightness ±0.1, contrast 0.8–1.2,
  horizontal flip; same transform for all frames of a clip). Feature extraction ≈0.07 s/clip on CPU.

### 9.4 Results (from `legacy/README.md`; CIs and chance-corrected scores computed in `legacy/ANALYSIS.md`)

| Model | Classes | Centered | Val acc | Test acc (unseen) | n | 95% CI (Wilson) | Chance | Chance-corrected | Seen-speaker acc |
|---|---|---|---|---|---|---|---|---|---|
| all 10 phrases | 10 | no | 0.390 | **0.320** | 300 | 0.27–0.38 | 0.10 | 0.24 | – |
| Thank you, How are you, I love this game, Stop navigation | 4 | no | 0.587 | 0.458 | 120 | 0.37–0.55 | 0.25 | 0.28 | 0.887 |
| same, via live WebSocket pipeline | 4 | no | – | 0.462 | 119 | 0.38–0.55 | 0.25 | 0.28 | – |
| Stop navigation, How are you, I love this game | 3 | **yes** | 0.767 | **0.667** | 90 | 0.57–0.76 | 0.33 | 0.50 | **0.983** |
| Nice to meet you, I love this game | 2 | no | 0.725 | 0.550 | 60 | 0.43–0.67 | 0.50 | 0.10 | – |

Chance-corrected = (acc − chance)/(1 − chance). Additional findings: at 4 classes, predictions with
confidence ≥ 0.6 were correct only 52.7% of the time, and 28/119 fell below threshold (poor
calibration). Feature centering was the single biggest gain (≈0.46 → 0.67), because it removes speaker
identity from the features.

### 9.5 Root-cause analysis (summary of `legacy/ANALYSIS.md`)

Critical:
- **C1** Front end never learned lip motion: frozen ImageNet ResNet-18, per-frame 2D, no temporal
  3D conv, no lip-reading pretraining → features encode appearance/identity. Evidence: seen vs unseen
  gap of 32–43 points; centering helps.
- **C2** Only 10 training speakers (80 clips/phrase).
- **C3** Domain shift: MIRACL is voiced lab speech; live use is silent mouthing, different camera/room,
  JPEG-compressed, throttled frame rate.
- **C4** Closed-set softmax with no silence/unknown class → sliding mode could speak random phrases or
  trigger the emergency alarm on an idle mouth.

Major:
- **M1** Crop size scales with lip width per frame → cancels the spread/round lip cue.
- **M2** No temporal smoothing or roll alignment of the crop; landmark jitter looks like motion.
- **M3** Three different frame rates across training, recording and live use; fixed-T resampling
  discards duration.
- **M4** No illumination normalisation, weak augmentation cached as 3 fixed copies.
- **M5** Fragile motion-based trimming. **M6** Mouth too few pixels at normal distance.

Moderate: mirror mismatch between recorder and browser; evaluation leakage in `--demo` splits;
Stage B val = test; mean pooling over time blurs phrases with shared prefixes; uncalibrated confidence;
sliding window 1.6 s vs ≈0.8 s training clips; environment fragility.

Scaling extrapolation: chance-corrected skill was flat (≈0.25) from 4 to 10 classes, so 15–20 phrases
would give ≈20–25% unseen-speaker accuracy.

### 9.6 How Generation 2 addresses each Generation-1 failure

| Gen-1 problem | Gen-2 answer |
|---|---|
| C1 appearance features, no temporal front end | Lip-reading-pretrained 3D-conv/ResNet + Conformer (Auto-AVSR) trained on thousands of LRS3 speakers (+ auto-labelled data) |
| C2 10 speakers | Pretrained on large-scale multi-speaker data; no in-house training needed |
| C4 closed set, no reject class | Open-vocabulary sentence transcription; user always sees and can correct text; no automatic alarms |
| M1/M2 crop | Upstream landmark-based alignment to a reference face **[VERIFY smoothing details]** |
| M3 inconsistent frame rates | Everything normalised to 25 fps (recorder writes fixed 25 fps; backend/engine re-encode with ffmpeg); duration preserved (no fixed-T resampling) |
| m1 mirroring | Neither recorder nor browser stream is mirrored |
| m5 uncalibrated confidence | Replaced by n-best list + LLM + user choice ("Did you mean") |
| No language knowledge | Subword LM in beam search + LLM with conversational context |
| Mean-pooled classifier | Autoregressive attention decoder + CTC |

---

## 10. Software engineering and reproducibility

- **Team process (`docs/workflow.md`):** three people, ownership by folder (A: engine + backend,
  B: eval, C: frontend), four feature branches, PRs with one review, `main` must always run. The API
  contract was agreed first and a mock backend let the UI be built in parallel with the ML work.
  Timeline: prototype 2026-11-28; restructure and skeleton 2026-11-30; engine, backend, LLM correction
  and UI merged 2026-12-01 (PRs #1–#3).
- **Environments:** two Python envs — repo `.venv` (3.12, backend mock/eval tooling) and
  `~/.venvs/vocasight` (3.10, torch + Auto-AVSR). Node 18+ for the frontend.
- **Run:** `.\run_backend.ps1` (activates env, sets `PYTHONUTF8`, serves on 127.0.0.1:8000) and
  `npm run dev` in `frontend/` (http://localhost:5173).
- **Not in git:** model weights, data, clips, results, `.env` (API key) — by policy.
- **Reproducibility checklist for the paper:** model + LM file IDs (§4.1), decode config (§4.2),
  library pins (§4.3), LLM model id + temperature 0 + seed 0 (§5.3) — note Groq-hosted model versions
  can change, so record the evaluation date.

---

## 11. Ethics, privacy and limitations

**Privacy.** Face video is biometric data. Clips are processed in a temporary directory that is
deleted after each request; nothing is stored server-side. However, the LLM step sends the *text*
(n-best + last 5 chat lines) to a third-party API (Groq). Recorded evaluation clips are kept off git on
a shared drive. For the paper: state consent of the three speakers; note lip reading's surveillance
dual-use concern and that this system requires a cooperative, frontal user at arm's length.

**Limitations.**
1. Zero-shot: no fine-tuning on webcam/silent-speech data; LRS3 is TED-talk voiced speech.
2. Small evaluation: 3 speakers × 30 sentences, team members only, English only.
3. Sentence set is short and common — favourable to the LM/LLM priors; results may not transfer to
   names, numbers, rare words.
4. LLM correction can hallucinate from history (observed), rate-limits on free tier, adds a network
   dependency and up to 3 s latency; provider-hosted model may change over time.
5. ≈6 s per clip on a laptop GPU — acceptable for turn-taking chat, not for real-time captioning.
   CPU-only is much slower.
6. Push-to-record: no automatic voice/speech activity detection; one face, one sentence per clip,
   0.5–15 s.
7. Browser dependency: Chrome/Edge for MediaRecorder and speech recognition (which itself uses a
   cloud service).
8. Known dev-dependency advisories (vite/esbuild) — not relevant to results, but disclose if asked.

---

## 12. Future work (from `docs/workflow.md` Phase 3 and the analysis)

- Fine-tune Auto-AVSR on the team's clips (and/or silent-speech data); measure the gain.
- Automatic speech start/stop detection (visual activity detection) instead of buttons.
- "Approach 3": frozen Auto-AVSR front end + own BiLSTM + self-attention + CTC head trained on GRID +
  own clips.
- Constrain LLM output (edit distance to n-best, reject exact history copies), local LLM to remove the
  network/privacy dependency, use n-best scores as LLM input.
- Speed: GPU face detection, tracking, smaller beam; streaming decoding.
- Per-user enrolment/personalisation (Gen-1 showed seen-speaker accuracy far exceeds unseen).
- Larger, more diverse evaluation (more speakers, lighting/distance conditions, voiced vs silent).

---

## 13. Suggested paper structure

1. **Abstract** — §0.
2. **Introduction** — motivation and users (§1), contributions:
   (i) an end-to-end webcam lip-reading chat system on consumer hardware;
   (ii) n-best extraction + viseme-aware, context-conditioned LLM correction with robust fallback;
   (iii) a human-in-the-loop n-best UI;
   (iv) an empirical analysis of why a frozen-feature closed-set classifier fails across speakers
   (Gen 1) vs a pretrained sentence-level VSR (Gen 2);
   (v) a small speaker-independent evaluation of raw vs corrected WER.
3. **Related work** — §2.
4. **Method** — system (§3), VSR engine (§4), LLM correction (§5), UI (§6).
5. **Experimental setup** — data (§8.1), metrics (§8.2), hardware (§4.4), baseline (§9).
6. **Results** — Gen-1 table (§9.4); Gen-2 WER table (§8.3, to fill); correction breakdown;
   latency (§4.4); LLM unit tests (§5.5).
7. **Discussion** — design lessons (§9.5–9.6), LLM failure modes (§5.6), domain shift.
8. **Limitations and ethics** — §11.
9. **Conclusion and future work** — §12.

### Suggested figures and tables

- Fig. 1: system architecture diagram (§3).
- Fig. 2: screenshot of the chat UI with a corrected sentence, raw text and "Did you mean" chips.
- Fig. 3: example mouth-ROI frames (Gen-1 crop vs Gen-2 aligned crop) — illustrates M1/M2.
- Fig. 4: per-speaker WER bars, raw vs corrected vs oracle.
- Fig. 5: Gen-1 accuracy vs number of classes, seen vs unseen, with chance line.
- Fig. 6: latency breakdown stacked bar (§4.4).
- Table: Gen-1 results (§9.4); Gen-2 WER (§8.3); decode/LLM hyper-parameters (§4.2, §5.3);
  qualitative examples (ref / raw / n-best / corrected), including one history-copy failure.

---

## 14. Checklist of things still to do before writing

- [ ] All three speakers record the 30 sentences (`python eval/record.py --speaker <name>`).
- [ ] Run `python eval/wer.py --corrected` in the `~/.venvs/vocasight` env; keep `results/wer.csv`.
- [ ] Add oracle WER, CER, sentence accuracy, bootstrap CIs and paired test to `wer.py` (or a notebook).
- [ ] Run the history ablation (empty history) and n-best size ablation.
- [ ] Run `python eval/test_correct.py`; record pass count and latency; note the date and model id.
- [ ] Measure end-to-end latency over all clips and CPU-only latency once.
- [ ] Record speaker metadata, camera, lighting, distance, voiced vs silent.
- [ ] Take UI screenshots and ROI example frames.
- [ ] Verify all [VERIFY] citations/architecture details against the Auto-AVSR paper and upstream repo.
- [ ] Get written consent from speakers whose face images appear in figures.
