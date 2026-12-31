# VocaSight: complete project guide

How the whole project works, how each part is implemented, and what was done to improve accuracy and
confidence.

**Snapshot: 2026-12-31**, branch `chatbot`, *including uncommitted work* (second lip-reading model,
confidence check, correction limits, better video quality). It is newer than
[`PROJECT_HANDBOOK.md`](PROJECT_HANDBOOK.md), which describes the app as of 2026-12-08. Where the two differ,
this file is right.

Labels used for numbers:

- **Measured**: run on our clips; the date and clip set are given.
- **Code comment**: recorded in the source by whoever tuned it; raw output not saved, so not re-checked here.
- **Published**: from the model authors, on their own test set.

## Contents

1. [Summary](#1-summary)
2. [Why lip reading is hard](#2-why-lip-reading-is-hard)
3. [Architecture](#3-architecture)
4. [One sentence, start to finish](#4-one-sentence-start-to-finish)
5. [Video capture and preparation](#5-video-capture-and-preparation)
6. [Model 1: Auto-AVSR](#6-model-1-auto-avsr)
7. [Model 2: USR 2.0 Huge](#7-model-2-usr-20-huge)
8. [Combining the two models](#8-combining-the-two-models)
9. [Confidence: what it is and how it is used](#9-confidence-what-it-is-and-how-it-is-used)
10. [LLM correction](#10-llm-correction)
11. [How accuracy was improved](#11-how-accuracy-was-improved)
12. [Results](#12-results)
13. [Backend](#13-backend)
14. [API](#14-api)
15. [AI chat](#15-ai-chat)
16. [Frontend](#16-frontend)
17. [Evaluation tools and data](#17-evaluation-tools-and-data)
18. [Generation 1: the first prototype](#18-generation-1-the-first-prototype)
19. [Setup and running](#19-setup-and-running)
20. [Settings](#20-settings)
21. [Performance and memory](#21-performance-and-memory)
22. [Tests](#22-tests)
23. [Known problems](#23-known-problems)
24. [Privacy, security and licences](#24-privacy-security-and-licences)
25. [Next steps](#25-next-steps)
26. [Repository map](#26-repository-map)
27. [Team and history](#27-team-and-history)
28. [Glossary](#28-glossary)
29. [References](#29-references)

---

## 1. Summary

A person mouths a sentence to a webcam. VocaSight reads their lips, without audio, and shows the sentence
as text in a chat. It is meant for people who can move their lips but cannot use their voice, and for places
where speaking is not possible.

For each recording the app:

1. converts the video to 25 frames per second;
2. finds the face and cuts out the mouth;
3. runs **two pretrained lip-reading models**, Auto-AVSR and USR 2.0 Huge;
4. combines their guesses into one ranked list of up to five sentences;
5. checks how far the best guess is ahead of the others;
6. if it is not clearly ahead, asks a **large language model (LLM)** to choose or repair a guess, using the
   recent conversation;
7. rejects the LLM's answer if it does not match what the lips showed;
8. shows the sentence with **"Did you mean"** alternatives, so the user has the last word.

The other person can reply by voice (**Listen**) or by typing. The user can also switch to a chat with an AI.
The app never speaks: a wrong sentence said aloud could mislead people, while text can be checked first.

**We did not train either lip-reading model.** Both are used as published. Our work is the pipeline around
them: capture, conversion, running and combining both models, the confidence check, the correction and its
limits, the interface, and the evaluation. The only network the team trained is the Generation 1 classifier
([section 18](#18-generation-1-the-first-prototype)).

---

## 2. Why lip reading is hard

- **Different sounds look the same.** "Pat", "bat" and "mat" are nearly identical on the lips. A group of
  look-alike sounds is called a *viseme*. Common groups: p/b/m, f/v, t/d/n, k/g, s/z, ch/j/sh. K, g and h are
  barely visible at all.
- **People differ** in lip shape, facial hair and speaking style.
- **Webcams differ** in resolution, compression, frame rate, light and angle.
- **Conversation is open-ended.** Any sentence is possible, not one from a fixed list.

Since video alone is ambiguous, the design does three things: it keeps several guesses, uses language and
context to choose between them, and lets the user correct the result.

---

## 3. Architecture

```
┌──────────────── Browser: React + Vite, port 5173 ─────────────────┐
│ Camera 1280×720 → MediaRecorder at 8 Mbit/s → video clip           │
│ Chat · "Did you mean" · Edit · Listen · AI chat · Metrics          │
└───────┬───────────────────────────────────────────────┬────────────┘
        │ POST /transcribe (clip + last 5 messages)     │ POST /chat
┌───────▼──────────── Backend: FastAPI, port 8000 ──────▼────────────┐
│ ffmpeg: 25 fps, H.264, crf 12, no audio       Groq gpt-oss-120b     │
│ length check: 0.5–15 s                        (AI conversation)     │
│                                                                    │
│ engine/transcribe.py                                               │
│   ┌ Auto-AVSR: MediaPipe → align → crop → network + LM → 20 guesses │
│   ├ USR 2.0:   MediaPipe → align → crop → network      → 20 guesses │
│   └ combine: 80% Auto-AVSR + 20% USR 2.0 → best 5 with scores       │
│                                                                    │
│ eval/correct.py                                                    │
│   best guess ≥ 70% of the total? ── yes → keep it, skip the LLM     │
│                     └─ no → Groq gpt-oss-20b (then 120b), 3 s limit │
│                             → checks → corrected sentence           │
└────────────────────────────────────────────────────────────────────┘
```

| Part | Technology | Location |
|---|---|---|
| Interface | React 18, Vite 5, plain CSS, lucide icons | `frontend/` |
| API | FastAPI on uvicorn, Python 3.10 | `backend/` |
| Lip reading | PyTorch 2.7.1 with CUDA, ESPnet, MediaPipe, OpenCV | `engine/`, `third_party/` |
| Correction | Groq API | `eval/correct.py` |
| Evaluation | OpenCV recorder, jiwer | `eval/` |

There are **two Python environments**. `~/.venvs/vocasight` (Python 3.10) has the models and runs the real
backend. The repo's `.venv` (Python 3.12) has no PyTorch and only runs the mock backend. The mock returns
canned answers through the same API, so the interface can be developed without a GPU.

---

## 4. One sentence, start to finish

| # | Where | What happens |
|---|---|---|
| 1 | Browser | The camera opens at 1280×720, 30 fps if available, without audio. The preview is mirrored; the recording is not. |
| 2 | Browser | **Record** starts a `MediaRecorder` (VP9, else VP8, else MP4) at 8 Mbit/s. It stops by itself at 14.5 s. |
| 3 | Browser | **Stop**: clips under 0.5 s are refused. Others go to `/transcribe` with the last 5 messages of the open chat. |
| 4 | Backend | Checks the history format, saves the upload in a temporary folder, rejects empty files. |
| 5 | Backend | ffmpeg converts to 25 fps H.264. ffprobe then measures the length, which must be 0.5–15 s. |
| 6 | Engine | A lock lets one clip at a time use the GPU. |
| 7 | Engine | Each model needs its own face alignment. USR 2.0's crop runs in a second thread while Auto-AVSR works. |
| 8 | Engine | Auto-AVSR gives up to 20 guesses with scores. |
| 9 | Engine | USR 2.0 gives up to 10 (its beam size). If it fails, Auto-AVSR's guesses are used alone. |
| 10 | Engine | The lists are combined; the best 5 are kept. The first is `raw`. |
| 11 | Correction | If the best guess has at least 70% of the probability among the five, it is kept and the LLM is skipped. |
| 12 | Correction | Otherwise the LLM gets the five guesses and the recent chat, with 3 s to answer. |
| 13 | Correction | The answer is dropped if it rambles, looks different on the lips, or only adds words. |
| 14 | Backend | The temporary folder, with the video, is deleted. The result is returned as JSON. |
| 15 | Browser | The sentence appears with the raw reading, the alternatives and the time taken. |

---

## 5. Video capture and preparation

The mouth is a small part of the picture, so detail lost here cannot be recovered later.

| Step | Setting | Why |
|---|---|---|
| Camera | ideal 1280×720 (was 640×480) | More real pixels on the mouth. |
| Browser recording | 8 Mbit/s (was the browser default) | Heavy compression smears the lips. |
| ffmpeg quality | `-crf 12` (was the default, 23) | Lower means better quality. The code notes that 23 blurs the lips. |
| Frame rate | exactly 25 fps | Both models expect 25. Webcam clips vary; our first test clips were about 15 fps. |
| Audio | removed (`-an`) | Lip reading uses video only. |

```bash
ffmpeg -y -loglevel error -i upload.webm -r 25 -an -c:v libx264 -crf 12 -pix_fmt yuv420p clip_25fps.mp4
```

The length is measured after conversion because browser WebM files often have no duration in the header.
`engine.transcribe()` also checks the frame rate and converts if needed, so it works on raw files when the
evaluation scripts call it directly.

### From face to mouth crop (Auto-AVSR)

1. **Detect the face** in every frame with MediaPipe. Four points are kept: both eyes, nose and mouth centre.
2. **Fill gaps**: frames without a face get positions interpolated from their neighbours.
3. **Smooth** the points over up to 6 frames each side, so detector jitter does not look like lip motion.
4. **Align**: rotate, scale and shift each frame so the points match an average face.
5. **Crop** a 96×96 gray patch around the mouth, then keep the central 88×88.
6. **Normalise**: divide by 255, subtract 0.421, divide by 0.165.

USR 2.0 follows the same idea with its own face landmark model and code, and the same final 88×88 size and
normalisation. That is why the crop has to be made twice.

---

## 6. Model 1: Auto-AVSR

The main model: checkpoint `LRS3_V_WER19.1` from the repository
`Visual_Speech_Recognition_for_Multiple_Languages`. **Published** word error rate: 19.1% on LRS3, a test set
of TED talks. Webcam clips are different material, so that figure does not carry over to us.

| Part | Detail |
|---|---|
| Visual front end | 3D convolution (captures motion between frames), then ResNet-18 |
| Encoder | 12 Conformer layers, size 768, 12 heads, convolution kernel 31 |
| Decoder | 6 Transformer layers |
| Vocabulary | 5,049 tokens (word pieces plus blank and end markers) |
| Language model | separate 16-layer Transformer, used during decoding |
| Decoding | beam search, width 40; decoder 0.9, CTC 0.1, language model 0.3 |
| Files | about 1.0 GB model, 215 MB language model |

**How it writes a sentence.** The encoder turns the mouth crops into features. The decoder builds the sentence
piece by piece. Beam search keeps the 40 best partial sentences at each step. Each is scored by the decoder,
by CTC (which checks the text lines up with the video over time) and by the language model (which prefers
real English).

### What we added (`engine/transcribe.py`)

- **All the guesses, not just one.** The original code computes many finished sentences and returns the first.
  Our subclass `NBestAVSR` returns up to 20 distinct ones with scores. Everything after this step depends on it.
- **Merged duplicates.** Different word pieces can spell the same sentence; only the best score is kept.
- **Loaded once** at startup, behind a lock, then reused. If loading fails, the next request tries again.
- **Clear errors**: `FaceNotFoundError`, `ModelNotReadyError`, `ValueError` for unreadable video.
- **A Windows fix.** The original reads its token file with the system encoding and crashes on `▁`. We give that
  one module a UTF-8 `open()`.
- `third_party/` stays unmodified.

---

## 7. Model 2: USR 2.0 Huge

A second, larger model that makes different mistakes (`engine/usr2.py`). **Published** word error rate for lip
reading: 17.6% on the authors' test. It can also use audio, but we never give it any.

| Part | Detail |
|---|---|
| Encoder | 32 Transformer layers, size 1280, 16 heads |
| Decoder | 9 layers |
| Vocabulary | 1,049 tokens |
| Decoding | beam 10, decoder 0.9, CTC 0.1, no separate language model |
| File | `models/usr2/huge.pth`, 7.6 GB |

Making it fit and run beside Auto-AVSR on a 6 GB laptop GPU took some work:

- **Half precision** on the GPU: about 2.3 GB instead of 7.6. Score bookkeeping stays in full precision.
- **Memory-mapped loading** into an empty model skeleton, so there is no second full copy in RAM.
- **Audio part removed**, since it is unused.
- **Beam 10 instead of 40.** Code comment: 40 was no better on our clips and four times slower.
- **Clashing packages.** Both projects contain a different package called `espnet`. The loader briefly hides
  one while importing the other, then restores it.
- **Face detector loaded from bytes**, because MediaPipe mishandles absolute Windows paths.

It is optional. It loads only if CUDA, the code and the weights are all present. If it does not fit or fails on a
clip, Auto-AVSR carries on alone. Set `VSR_BIG_MODEL=0` to turn it off.

---

## 8. Combining the two models

Two models that make *different* mistakes can beat either one. A sentence both consider likely should win over
one that only one of them likes.

`combine()` does this:

1. Lowercase every guess and unify spellings such as "to day" and "today", so matching sentences meet.
2. Keep each sentence's best score per model.
3. If a sentence is missing from one model's list, give it that model's *lowest* listed score. It is penalised but
   not removed.
4. Average the log scores: **`0.8 × Auto-AVSR + 0.2 × USR 2.0`**.
5. Sort, best first, and keep 5.

**Why 0.2?** Code comment: on 60 clips from two speakers, USR weights from 0.2 to 0.35 beat either model alone.
The two models' scores are on different scales, so 0.2 does not mean USR 2.0 has exactly a 20% say.

*Example with made-up scores.* The first guess is wrong, and the second model corrects it:

| Sentence | Auto-AVSR | USR 2.0 | Combined |
|---|---|---|---|
| and i have some water | −3.0 | −9.0 | −4.2 |
| **can i have some water** | −3.4 | −1.0 | **−2.92** |

---

## 9. Confidence: what it is and how it is used

The models give each sentence a log score, not a percentage. A single score says little, since longer sentences
tend to score lower. What matters is **how far the best guess is ahead of the others**. `is_sure()` turns the
five scores into shares that add up to 1 (softmax):

```
confidence = e^s1 / (e^s1 + e^s2 + e^s3 + e^s4 + e^s5)
```

- **0.70 or more**: "sure". The sentence is kept and the LLM is not asked.
- **Below 0.70**: "not sure". The LLM is asked to help.

| Five scores | Confidence | Result |
|---|---|---|
| −2, −6, −7, −8, −9 | 0.97 | sure |
| −3.0, −3.2, −3.5, −4.0, −4.5 | 0.33 | ask the LLM |

### What "improving confidence" means here

We did not raise a number for its own sake; a higher score on a wrong sentence would be worse. What changed is
**how the confidence is made and used**:

1. The scores used to be thrown away. Now they are kept and passed to the correction step.
2. They combine two models. When both agree on a sentence it pulls ahead; when they disagree the gap shrinks.
3. They decide something: clear readings are protected from the LLM, which used to change right answers too.
4. Clear readings are also faster, with no network call.

### Limits

- **It is not the chance of being right.** It compares only the five listed sentences. If the real one is not on
  the list, a wrong one can still score 0.99.
- We checked this on saved output from Auto-AVSR *alone* (30 clips of one speaker, 2026-12-31):

  | Threshold | Clips called sure | Exactly right |
  |---|---|---|
  | 0.5 | 22 | 12 |
  | 0.6 | 21 | 12 |
  | **0.7** | **18** | **11** |
  | 0.8 | 14 | 8 |
  | 0.9 | 13 | 8 |

  Below 0.6 every reading was wrong, so *low* confidence is a reliable warning. *High* confidence is not proof.
  Several "sure" misses are close, such as "thank you so much **for your help**". The rate for the current
  two-model system is in [section 12](#12-results).
- 0.70 was chosen from 30 clips of one speaker, so it may not suit everyone.
- The number is **not shown** in the interface and is not in the API response.

---

## 10. LLM correction

`eval/correct.py`. The lip-reading models see one sentence. The LLM also sees the conversation, so it can tell
that after "You look thirsty", "a glass of water" is more likely than "a glass of wine".

### Steps

1. Remove empty guesses. If the best guess is sure, return it.
2. Send the five ranked guesses and up to 5 recent messages to Groq.
3. Try `openai/gpt-oss-20b`; if it fails or returns nothing, try `openai/gpt-oss-120b`. **Both share one 3 s limit.**
4. Clean the reply: first line only, without quotes or numbering.
5. Check it (below). If anything is wrong, return the best guess.

Settings: temperature 0 and seed 0 for repeatable answers, low reasoning effort for speed, 512 tokens at most, no
automatic retries.

### The instruction

> You fix the output of a lip-reading model. You get the recent conversation and a ranked list of the model's
> guesses for one spoken sentence (best first). The guesses are lowercase, unpunctuated, and may contain errors
> between words that look the same on the lips: p/b/m, f/v, t/d/n, k/g, s/z, ch/j/sh, and similar.
>
> Use the conversation to choose the guess the speaker most likely said. If no guess fits, minimally repair the
> best one by swapping look-alike sounds. Do not add new meaning, extra words, or commentary, and do not answer
> the speaker.
>
> Reply with only that one sentence, in normal sentence case with punctuation.

### Checks that stop it making things up

An LLM can write a sensible sentence that nobody said. Its answer is dropped if:

- **it is too long**: over 2 words longer than the longest guess;
- **it only adds words** to the best guess;
- **it looks different on the lips.** Letters are replaced by their look-alike group (b, m → p; v → f; d, n, l → t;
  z, c, j, x → s), k, g and h are removed, and the result is compared with every guess. Similarity must be at least
  **0.75**.

An answer that matches one of the guesses always passes the last two checks.

| | "pass me the ben" | "pass me the pen" | "good night everyone" |
|---|---|---|---|
| Lip shape | `passpitipit` | `passpitipit` | `oottitifirioti` |
| Against "pass me the ben" | – | identical: allowed | similarity 0.40: dropped |

The comparison uses spelling, not real pronunciation, so it is rough.

**It never breaks the app.** With no key, no internet, a rate limit, a timeout or a bad reply, the user still gets
the best lip-reading guess.

### A version that was tried and not kept

`results/correction_experiment.patch` holds a bigger design: the LLM proposed 3–5 sentences and rated each for
naturalness and fit; the app marked results as unsure and asked the user to confirm. It used all 20 guesses, a 6 s
limit and a 0.6 threshold. It is not in the current code. The smaller version kept its useful parts: the
confidence check, the lip-shape comparison, the added-words check, the fallback model and the better video
quality. The patch does not record why it was dropped.

---

## 11. How accuracy was improved

In order of when they were made:

| # | Change | Problem it solves | Evidence |
|---|---|---|---|
| 1 | Pretrained sentence model instead of our phrase classifier | The classifier learned faces, not lips: 98.3% on known speakers, 66.7% on new ones, with 3 phrases | Measured, [section 18](#18-generation-1-the-first-prototype) |
| 2 | Convert every clip to 25 fps | At the wrong rate, speech looks too fast or too slow to the model | Needed by the model; effect not measured separately |
| 3 | Keep several guesses | The right sentence is often not the first | Measured: 12 of 30 right at rank 1, 17 in the top 5, 19 in the top 20 (Auto-AVSR alone, `rhea`) |
| 4 | LLM correction with chat context | Look-alike words | Measured 2026-12-09, `rhea`: word error rate 45.1% → 39.1% |
| 5 | "Did you mean" and Edit | Some errors only the user can fix | Not measured |
| 6 | 720p, 8 Mbit/s, crf 12 | Compression blurs the lips | See below |
| 7 | Second model, combined scores | One model's mistakes go unchecked | Measured, `rhea`: 41.4% → 36.8% before correction. Code comment: one speaker had 8% of words wrong, against 11% and 18% for the two models alone (see note) |
| 8 | Skip the LLM when sure | The LLM could change correct sentences | Measured: no correct sentence was broken in 60 clips ([section 12](#12-results)) |
| 9 | Lip-shape and added-words checks | The LLM invented sentences or copied the chat | Not measured separately |
| 10 | Fallback LLM | Rate limits and empty replies meant no correction | Measured: it stepped in 7 times in 60 clips |

**About change 6.** Auto-AVSR alone went from 45.1% (2026-12-09) to 41.4% (2026-12-31) on the same 30 `rhea`
clips. The better ffmpeg quality was probably the cause, but the saved files do not record the exact settings, so
this is not proof. These clips came from the recorder, so they do not show the effect of the *browser's* new
settings.

**About change 7.** The 8% in the code comment was **not reproduced**: through the app, the better speaker has 14.3% before
correction and 10.5% after. The comment does not say how it was measured, so quote the figures in section 12 instead.
For `rhea`, combining improved the word error rate but not the number of right sentences in the top 5 (17 before, 16 now).

Changes 6 to 10 are recent and uncommitted.

---

## 12. Results

### Current system

Measured 2026-12-31 on the running app: every clip sent to `POST /transcribe`, both models on, correction on, no chat
history.

| | `niladri` | `rhea` | Both |
|---|---|---|---|
| Clips / words | 30 / 133 | 30 / 133 | 60 / 266 |
| Word error rate, lip reading only | 14.3% | 36.8% | 25.6% |
| **Word error rate, after correction** | **10.5%** | **33.1%** | **21.8%** |
| Exact sentences, lip reading only | 21 | 13 | 34 |
| **Exact sentences, after correction** | **24 (80%)** | **16 (53%)** | **40 (67%)** |
| Right sentence among the 5 guesses | 26 | 16 | 42 (70%) |

**The LLM correction** was asked about 22 clips. It turned 6 wrong sentences into exact ones and broke none that were
right. The main model hit its rate limit 7 times; the fallback model answered each time.

| Said | Lip reading | After correction |
|---|---|---|
| can i have some water | and i have some water | Can I have some water? |
| i need to see a doctor | and it is a doctor | I need to see a doctor. |
| what time is it now | what name is it now | What time is it now? |
| i am hungry | i am ugly | I am hungry. |
| please close the door | please go to the lord | Please close the door. |
| i am very happy today | i need to take my money | I need to take my medicine. *(still wrong)* |
| where are my keys | where are my gates | Where are my kids? *(still wrong)* |

**The confidence check**

| | Clips | Lip reading exactly right |
|---|---|---|
| Sure (LLM skipped) | 38 | 30 (79%) |
| Not sure (LLM asked) | 22 | 4 (18%), and 10 (45%) after correction |

So the check separates good readings from bad ones well, but **about 1 in 5 "sure" readings is not exact**: 1 of 20 for
`niladri`, where "let's go" was read for "let us go", and 7 of 18 for `rhea`.

### Earlier measurements on the same speaker (`rhea`, 30 clips, 133 words)

| Setup | Date | Word error rate | Exact sentences |
|---|---|---|---|
| Auto-AVSR | 2026-12-09 | 45.1% | 12 / 30 |
| Auto-AVSR + first LLM correction | 2026-12-09 | 39.1% | 15 / 30 |
| Auto-AVSR | 2026-12-31 | 41.4% | 12 / 30 |
| **Both models** | 2026-12-31 | **36.8%** | 13 / 30 |
| **Both models + current correction** | 2026-12-31 | **33.1%** | **16 / 30** |

The rows were not all run the same way: the 41.4% run used `wer.py` directly, the others went through the backend, which
encodes the video once more. Small differences may come from that.

The **Metrics tab in the app still shows the 2026-12-09 numbers**. It is a static page (`frontend/src/metrics.js`)
and does not include the second model.

### Reading these numbers fairly

- **Two speakers with 30 short everyday sentences each.** Enough to compare versions, not to promise an accuracy.
- **The settings were tuned on these same clips** (the 0.2 weight and the 0.7 threshold), so results on new people
  will probably be worse.
- Speakers differ a lot, so the average hides a wide range.
- Word error rate is strict: "thank you so much for your help" instead of "thank you so much" counts as three errors.
- The clips were sent without chat history, so the benefit of context is not included.

**The third speaker's clips are unusable.** All 30 files in `data/clips/ritika` contain about one frame (average
0.06 s). The model answered "the" to nearly all of them. That is a recording failure, not a lip-reading result, so
they are left out and **need to be recorded again**. The 96.2% error in `results/raw_ritika.csv` must not be quoted.

---

## 13. Backend

`backend/main.py`, FastAPI.

- **Startup** loads both models before the first request. If loading fails, the server still runs: `/health`
  answers and `/transcribe` returns 503 and tries again.
- **Threads**: ffmpeg, the models and the correction run in worker threads, so the server stays responsive. A lock
  allows one clip at a time on the GPU.
- **Temporary files** live in a folder that is deleted after every request, also after errors.
- **Logging**: one line per clip with length, raw text, engine time, corrected text and LLM time. An LLM time of
  0.00 s normally means the model was sure.
- **Errors** always have the same shape, so the interface can show a helpful message.

`backend/mock_main.py` returns four canned answers after 0.5–1 s, and a canned AI reply.

`run_backend.ps1` activates the Python 3.10 environment, warns if ffmpeg is missing, turns on UTF-8 and starts
uvicorn on `127.0.0.1:8000`. Options: `-Port`, `-BindHost`, `-Reload`.

---

## 14. API

The contract is [`docs/api.md`](api.md). Tell the team before changing it.

**`POST /transcribe`** (multipart form): `video` (file, required) and `history` (JSON list of strings, optional).

```json
{
  "raw": "and i have some water",
  "nbest": ["and i have some water", "can i have some water", "i have some water"],
  "corrected": "Can I have some water?",
  "time_taken": 6.63
}
```

`time_taken` covers everything in the engine (face detection, cropping, both models) but not the backend's ffmpeg
step or the LLM. When the LLM is skipped, `corrected` equals `raw` and the browser adds the capital and punctuation.

**`POST /chat`** (JSON): `{"messages": [{"role": "user", "content": "Hi"}]}` returns `{"reply": "..."}`.

**`GET /health`** returns `{"status": "ok", "mock": false}`. It only means the server is up, not that the models loaded.

Errors look like `{"error": {"code": "no_face", "message": "..."}}`:

| Status | Code | Meaning |
|---|---|---|
| 400 | `empty_video` | Empty file |
| 400 | `bad_history` | History is not a list of strings |
| 400 | `bad_clip` | Not between 0.5 and 15 s |
| 422 | `bad_video` | ffmpeg cannot read it |
| 422 | `no_face` | No face in any frame |
| 500 | `transcribe_failed` | Unexpected model error |
| 503 | `model_not_ready` | Weights, packages or ffmpeg missing |
| 400 | `bad_messages` | Chat: last message is not from the user |
| 429 | `ai_busy` | Chat: rate limit |
| 502 | `ai_failed` | Chat: provider error or empty reply |
| 503 | `ai_not_configured` | Chat: key missing or rejected |
| 504 | `ai_timeout` | Chat: no answer in 20 s |

A missing `video` field gives FastAPI's own 422 with a `detail` field instead.

---

## 15. AI chat

`backend/chat.py` and `frontend/src/AiChat.jsx`. The user can lip-read or type to an AI instead of a person.

- Model: Groq `openai/gpt-oss-120b`, changeable with `CHAT_MODEL`. It differs from the main correction model so the
  two do not normally share a rate limit. (The correction's *fallback* is the same 120b model.)
- The AI is told that messages come from lip reading, may contain look-alike mistakes, and should be answered by
  their likely meaning, in one to three short sentences.
- The last 20 messages are sent. The backend stores nothing.
- Correcting the latest sentence drops the old answer and asks again. Only the latest one can be corrected, so
  earlier answers still make sense.
- The Person and AI conversations are separate, and switching is locked while recording.

---

## 16. Frontend

React, with no router, state library or CSS framework.

| File | Contents |
|---|---|
| `App.jsx` | Camera, recording, chat, alternatives, Listen, errors, tabs |
| `AiChat.jsx` | AI replies and the typing box |
| `api.js` | Calls to the backend, timeouts, typed errors |
| `Metrics.jsx`, `metrics.js` | Metrics tab and its fixed data |
| `HowItWorks.jsx`, `HowItWorksArt.jsx` | Nine-step illustrated walkthrough of **Generation 1** |
| `styles.css` | Light lavender glass theme |

**Tabs:** Lip reading, Metrics & comparison, How it works. The first stays loaded in the background, so the camera and
chat survive a tab change.

**Recording states:** `idle` → `recording` → `reading` → `idle`.

**Features**

- **Did you mean**: the LLM's sentence and all five guesses, without duplicates. Clicking one replaces the sentence.
  The change is also used as context for the next sentence.
- **Edit**: takes back the latest message to record or type it again, with "Put it back" to undo.
- **Listen**: the browser's speech recognition (English) adds the other person's words. Chrome or Edge, and
  internet, are needed.
- **Typing box** in both conversations.
- **Status pill**: checks the backend every 10 s.
- **Tips**: face the camera, light in front, 50–70 cm away, natural lip movement.
- **Plain error messages** for every API error, with what to do.
- **Accessibility**: screen-reader announcements, labelled controls, visible focus, reduced-motion support.

---

## 17. Evaluation tools and data

| File | Purpose |
|---|---|
| `eval/sentences.txt` | 30 everyday sentences, such as "i need to see a doctor" |
| `eval/record.py` | Records one 25 fps clip per sentence and writes `transcripts.csv` |
| `eval/wer.py` | Runs the engine on all clips and prints word error rates |
| `eval/test_correct.py` | 8 live correction cases and 3 fallback checks |

**Word error rate** = (wrong + missing + extra words) ÷ words actually said. Lower is better. Before comparing, text is
lowercased and punctuation removed. Rates are computed over all words of a group, not averaged per clip.

```bash
python eval/record.py --speaker <name>     # SPACE start/stop · R redo · N next · Q quit
python eval/wer.py --corrected             # writes results/wer.csv
```

With `--corrected`, each speaker's earlier corrected sentences act as chat history. The sentences are unrelated, so
this is not a realistic conversation.

| Speaker | Clips | Average length | Usable |
|---|---|---|---|
| `niladri` | 30 | 2.16 s | yes |
| `rhea` | 30 | 3.00 s | yes |
| `ritika` | 30 | 0.06 s | **no, record again** |

Clips, weights and results are never committed.

---

## 18. Generation 1: the first prototype

In `legacy/` and git tag `v1-prototype`. This is the network the team trained. The "How it works" tab explains it.

```
webcam → lip landmarks → 88×88 gray crop → 24 frames
→ ResNet-18 (ImageNet weights, frozen): 512 numbers per frame
→ 2-layer bidirectional LSTM, 256 units each way → average over time
→ linear layer → softmax → one phrase from a fixed list
```

**Data:** MIRACL-VC1, 15 speakers × 10 phrases × 10 repetitions = 1,500 clips. Ten speakers for training, two for
validation, three never-seen speakers for testing.

**Training that was used:** ResNet frozen, LSTM and final layer trained with AdamW (learning rate 0.001, batch 32,
20 epochs), with shifted, flipped and brightness-changed copies. Full end-to-end training was planned but never
completed.

| Phrases | Accuracy, new speakers | By chance | Accuracy, known speakers |
|---|---|---|---|
| 2 | 55.0% | 50% | – |
| 3 (features centred) | **66.7%** | 33% | **98.3%** |
| 4 | 45.8% | 25% | 88.7% |
| 10 | 32.0% | 10% | – |

**Why it failed on new people, and what replaced it**

| Problem | Generation 2 |
|---|---|
| Features learned from everyday photos describe *how a face looks*, not how lips move | Networks trained on lip reading, with 3D convolution for motion |
| Only 10 training speakers | Models trained on large, many-speaker video collections |
| Fixed list; always picks something | Open vocabulary; the user can correct it |
| Crop scaled with lip width, hiding that very cue | Aligned to an average face, fixed scale |
| Every clip squeezed to 24 frames, losing timing | Real timing kept at 25 fps |
| Different frame rates and mirroring in training and use | One format everywhere, never mirrored |
| Confidence unreliable: only 52.7% right when at least 60% sure | Several guesses, a check, the LLM and the user |

Subtracting each clip's average features ("centring") helped most, because it removes part of the speaker's
identity. Full analysis: [`legacy/ANALYSIS.md`](../legacy/ANALYSIS.md).

The two generations solve different tasks on different data, so their percentages **cannot be compared directly**.

---

## 19. Setup and running

### Interface only, no GPU

```bash
python -m venv .venv
.venv\Scripts\activate
pip install fastapi "uvicorn[standard]" python-multipart
python backend/mock_main.py

cd frontend                     # second terminal
cp .env.example .env
npm install
npm run dev                     # http://localhost:5173
```

### Full system, once per computer

Reasons and details: [`engine/README.md`](../engine/README.md).

1. Create the Python 3.10 environment: `uv venv --python 3.10 --prompt vocasight --seed ~/.venvs/vocasight`, and activate it.
2. Clone the Auto-AVSR code:
   `git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages third_party/Visual_Speech_Recognition_for_Multiple_Languages`
3. Install, in this order:
   ```bash
   pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126
   pip install -r third_party/Visual_Speech_Recognition_for_Multiple_Languages/requirements.txt mediapipe
   pip install -r backend/requirements.txt
   pip install mediapipe==0.10.21 opencv-python==4.11.0.86
   pip install gdown
   pip check
   ```
4. Install ffmpeg: `winget install Gyan.FFmpeg`, then open a new terminal.
5. Download the Auto-AVSR model and language model with `gdown`, and unzip them where `engine/README.md` says.
6. Optional second model: `git clone https://github.com/ahaliassos/usr2 third_party/usr2`, and save "Huge
   (high-resource)" (7.6 GB) as `models/usr2/huge.pth`.
7. Optional LLM: copy `.env.example` to `.env` and set `LLM_API_KEY`.

The versions matter. Newer torchvision removed the video reader, newer MediaPipe removed the face detector we use, and
newer OpenCV needs a NumPy version that MediaPipe does not accept.

### Run

```powershell
.\run_backend.ps1               # wait for "Application startup complete" (about 50 s)
cd frontend; npm run dev        # second terminal
```

Open http://localhost:5173 in Chrome or Edge and allow the camera. The log should say "USR 2.0 Huge loaded; combining
both models". Record one sentence as a warm-up before a demo.

### Common problems

| Symptom | Fix |
|---|---|
| Backend offline | Start `run_backend.ps1`. After editing `frontend/.env`, restart `npm run dev`. |
| Model isn't ready | Read the backend log: weights, environment or ffmpeg is missing. |
| "USR 2.0 not loaded" in the log | Not enough GPU memory, usually. Close other GPU programs, or carry on with one model. |
| Can't see your face | More light in front, whole face in the frame. |
| Corrections never happen | Look for `[correct]` warnings: key, rate limit or timeout. |
| Listen doesn't work | Use Chrome or Edge, allow the microphone, check the internet. |
| Servers stop by themselves when started from Claude Code | It stops background programs when memory runs low. Use your own terminals. |

---

## 20. Settings

**Environment variables** (`.env` in the repo root, except the last)

| Name | Default | Meaning |
|---|---|---|
| `LLM_API_KEY` | empty | Groq key, for correction and AI chat |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Correction model |
| `LLM_FALLBACK_MODEL` | `openai/gpt-oss-120b` | Used if the first fails |
| `CHAT_MODEL` | `openai/gpt-oss-120b` | AI chat |
| `VSR_BIG_MODEL` | `1` | `0` turns USR 2.0 off |
| `VITE_API_BASE_URL` (`frontend/.env`) | `http://localhost:8000` | Backend address |

**Values in the code**

| Setting | Value | File |
|---|---|---|
| Frame rate | 25 | `engine/transcribe.py`, `backend/main.py` |
| Clip length | 0.5–15 s | `backend/main.py`, `App.jsx` |
| Guesses per model / returned | 20 / 5 | `engine/transcribe.py` |
| Weight of USR 2.0 | 0.2 | `engine/transcribe.py` |
| Beam, Auto-AVSR / USR 2.0 | 40 / 10 | upstream config / `engine/usr2.py` |
| Sure threshold | 0.70 | `eval/correct.py` |
| Minimum lip similarity | 0.75 | `eval/correct.py` |
| LLM time limit / history | 3 s / 5 messages | `eval/correct.py` |
| AI chat time limit / history | 20 s / 20 messages | `backend/chat.py` |
| Video quality | 1280×720, 8 Mbit/s, crf 12 | `App.jsx`, `backend/main.py` |
| Browser timeout | 60 s (chat 30 s) | `api.js` |

---

## 21. Performance and memory

RTX 4050 Laptop GPU with 6 GB, 24 GB RAM, both models, measured 2026-12-31:

| What | Value |
|---|---|
| Startup | 49.6 s |
| One clip in the engine, median | 5.4 s |
| One clip in total, median / slowest | 6.4 s / 10.3 s |
| LLM, when asked, median | 0.4 s |
| GPU memory in use, whole computer | about 5.1 of 6.1 GB |

- Little GPU memory is left. Other GPU programs can stop USR 2.0 from loading.
- With Auto-AVSR alone (2026-11-30), a 3.1 s clip took about 5.7 s, around 60% of it face detection and cropping on
  the CPU. That is the first place to look for speed.
- Clips are handled one at a time; a second user waits.
- A GPU is strongly advised. USR 2.0 is not used without one.

---

## 22. Tests

| Command | Checks | Needs |
|---|---|---|
| `python -m unittest backend.test_chat` | Chat replies, history limit, every error | nothing; **passed 2026-12-31** |
| `python engine/test_transcribe.py` | Three real clips through the engine | GPU, weights |
| `python eval/test_correct.py` | 8 corrections, 3 fallbacks | Groq key |
| `python eval/wer.py --corrected` | Accuracy on all clips | GPU, clips |

The last three were not run for this guide; section 12 measured the live app instead. There are **no automated tests** for
`combine()`, `is_sure()`, the lip-shape check or the frontend. The first three are small pure functions and easy to test.

---

## 23. Known problems

**Accuracy**

1. A confident reading can be wrong, and then the LLM is not asked ([section 9](#9-confidence-what-it-is-and-how-it-is-used)).
2. Tuned and tested on the same two people.
3. The third speaker's clips are broken.
4. The LLM's free tier hits its rate limit quickly. The fallback model usually covers it; otherwise the raw guess is used.
5. The LLM can still choose the wrong guess, or copy an old sentence that happens to look similar.
6. Keep one face in the picture. With several, the wrong one may be read.

**Out of date in the app or docs**

7. The header says "Lip reading → text → **speech**", but the app no longer speaks.
8. The Metrics tab shows results from before the second model.
9. The "How it works" tab describes only Generation 1.
10. "Usually about 8 s" is fixed text, written before the second model.
11. `README.md`, `engine/README.md` (its description of the return value) and `PROJECT_HANDBOOK.md` do not fully cover the
    recent changes.

**Technical**

12. `/health` says OK even if the models failed to load.
13. `python backend/main.py` is reachable from the local network; `run_backend.ps1` is not.
14. Recording a sentence again adds a second row to `transcripts.csv`, so it is counted twice.
15. Installing `backend/requirements.txt` can upgrade OpenCV beyond the version needed. Pin it again afterwards.
16. `npm audit` reports issues in the Vite development server.

---

## 24. Privacy, security and licences

- **Video stays on the computer running the backend** and is deleted after each request.
- **Text can leave it.** When the LLM is asked, the guesses and up to 5 messages go to Groq. The AI chat sends up to 20.
- **Listen** may send microphone audio to the browser maker's speech service.
- Evaluation clips show faces. Get consent, and keep them out of git.
- `.env` holds the API key and is ignored by git.
- The API has no login and accepts requests from any website. Fine on your own computer, not on the internet.
- **Auto-AVSR** is limited to non-commercial use. The **USR 2.0** code is MIT; whether that covers its weights is not stated.

---

## 25. Next steps

1. **Record `ritika` again** and check each clip's length afterwards.
2. **Test on new speakers** without changing any setting. This is the honest measure of accuracy.
3. **Re-check the 0.70 threshold and 0.2 weight** with more people.
4. **Measure each change separately**: each model alone, combined, with and without the LLM.
5. **Update** the header, the Metrics tab and the How it works tab.
6. **Show uncertainty** in the interface when the model is not sure.
7. **Collect feedback** with consent: a like saves the clip with its sentence, a dislike asks for the right one. The
   corrected mistakes are the most useful data for fine-tuning.
8. **Fine-tune** on such clips and keep the result only if it does better on speakers left out of training.
9. **Speed up** face detection, and detect the start and end of speech automatically.

---

## 26. Repository map

```
vocasight/
├── README.md, CLAUDE.md        introduction; rules for Claude Code
├── run_backend.ps1             starts the real backend
├── .env.example                settings template
├── backend/
│   ├── main.py                 API: upload → ffmpeg → engine → correction
│   ├── chat.py, test_chat.py   AI chat and its tests
│   ├── mock_main.py            fake backend for interface work
│   └── requirements.txt
├── engine/
│   ├── transcribe.py           Auto-AVSR, combining, transcribe()
│   ├── usr2.py                 USR 2.0
│   ├── test_transcribe.py      smoke test
│   └── README.md               model setup
├── eval/
│   ├── correct.py              confidence check, LLM correction, limits
│   ├── record.py, wer.py       recording and accuracy
│   ├── test_correct.py         live correction tests
│   └── sentences.txt, requirements.txt
├── frontend/src/               React app (section 16)
├── docs/                       API contract, workflow, handbook, paper notes, this guide
├── legacy/                     Generation 1
├── third_party/                model code (not in git)
└── models/, data/, results/    weights, clips, measurements (not in git)
```

---

## 27. Team and history

Work is split by folder: **A** engine and backend, **B** evaluation and correction, **C** frontend. The API contract was
agreed first, and the mock backend let everyone work in parallel. Changes reach `main` by pull request with one review.
Data, weights and `.env` are never committed.

| Date | Step |
|---|---|
| 2026-11-28 | Generation 1 prototype |
| 2026-11-30 | Moved to `legacy/`; new structure, API contract, mock backend, recorder |
| 2026-12-01 | Auto-AVSR engine with several guesses, real backend, LLM correction, chat interface; speech output removed |
| 2026-12-09 | First evaluation, on `rhea` |
| 2026-12-29 | Metrics tab |
| 2026-12-30 | How it works tab, AI chat |
| 2026-12-31 | Better video quality, USR 2.0, combined scores, confidence check, correction limits (**uncommitted**) |

---

## 28. Glossary

| Term | Meaning |
|---|---|
| Beam search | Building a sentence while keeping the best few candidates at every step |
| Conformer | Network layer combining attention (long range) and convolution (short range) |
| crf | Video quality setting in ffmpeg; lower is better quality and a bigger file |
| CTC | A method that checks text lines up with video over time |
| Fine-tuning | Training a finished model a little more on your own data |
| LLM | Large language model |
| Log score | The logarithm of a probability; closer to 0 is more likely |
| LRS3 | Large set of TED talk clips used to train and test lip reading |
| N-best | The list of the best N guesses |
| Softmax | Turns scores into shares that add up to 1 |
| Viseme | A group of sounds that look the same on the lips |
| VSR | Visual speech recognition: lip reading by computer |
| WER | Word error rate |

---

## 29. References

- **Auto-AVSR**: Ma et al., *Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels*, ICASSP 2023.
  Code: `github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages`
- **USR 2.0**: *Pay Attention to CTC: Fast and Robust Pseudo-Labelling for Unified Speech Recognition*, arXiv 2602.19316.
  Code: `github.com/ahaliassos/usr2`
- **LRS3**: Afouras, Chung, Zisserman, *LRS3-TED*, 2018.
- **Conformer**: Gulati et al., Interspeech 2020.
- **CTC with attention**: Watanabe et al., IEEE JSTSP 2017.
- **MIRACL-VC1**: Rekik, Ben-Hamadou, Mahdi, 2014.
- **MediaPipe**: Lugaresi et al., 2019.
- More sources, for the paper: [`research_paper_notes.md`](research_paper_notes.md).
