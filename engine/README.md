# engine/ — Auto-AVSR wrapper (owner: Person A)

`engine.transcribe(video_path) -> {"raw": str, "nbest": [str, ...], "time_taken": float}`

- Runs LRS3_V_WER19.1 + `lm_en_subword` with the MediaPipe detector, on CUDA when available.
- Model + LM are loaded **once** (cached `_load_model()`) on the first call. Call `engine.load_model()`
  at server startup to pay the ~5–10 s load up front. Importing `engine` never loads torch.
- Clips that aren't 25 fps (checked with ffprobe) are converted with ffmpeg to a temp file first.
- `nbest`: up to 5 distinct beam-search hypotheses, best first; `raw == nbest[0]`. All lowercase.
  This comes from subclassing upstream `AVSR` (its `infer()` keeps only `[:1]`); third_party is unmodified.
- Errors: `FaceNotFoundError` (no face in any frame), `ModelNotReadyError` (a `NotImplementedError`:
  weights, deps or ffmpeg missing, so the backend maps it to 503), `ValueError` (ffmpeg conversion failed).
- `PYTHONUTF8` no longer needs to be set by hand: the module gives upstream's token-file read a UTF-8 `open`.
  The env var alone can't fix it in-process (UTF-8 mode is fixed at interpreter startup).
- Must run in the `~/.venvs/vocasight` env. The repo-root `.venv` (3.12) has no torch, so there
  `transcribe()` raises `ModelNotReadyError`.

Test (original ~15 fps clips in `data/test/`): `python engine/test_transcribe.py`

## Setup

1. **Python 3.10 environment** (MediaPipe and the VSR repo do not support 3.13+; upstream
   says 3.8, but 3.10 works). Keep it **separate from the repo-root `.venv`**, which is
   Python 3.12 for backend/eval.
   - With conda: `conda create -y -n vocasight python=3.10 && conda activate vocasight`
   - Without conda or a system Python 3.10 (Windows), use [uv](https://docs.astral.sh/uv/),
     which downloads a managed 3.10:
     ```bash
     uv venv --python 3.10 --prompt vocasight --seed ~/.venvs/vocasight
     ~/.venvs/vocasight/Scripts/activate     # PowerShell: & "$HOME\.venvs\vocasight\Scripts\activate"
     ```
2. **Clone the VSR repo into `third_party/`** (it is gitignored):
   ```bash
   git clone https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages third_party/Visual_Speech_Recognition_for_Multiple_Languages
   ```
3. **Install dependencies** (order matters: the pins in step 3c downgrade what 3b pulls in)
   - a. PyTorch, **pinned to 2.7.1**. With an NVIDIA GPU (check `nvidia-smi`):
     `pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126`
     (CPU only: use `.../whl/cpu`.) Check: `python -c "import torch; print(torch.cuda.is_available())"`.
     Newer torchvision (0.29) removed `torchvision.io.read_video`, which the repo uses to decode video
     (`AttributeError: module 'torchvision.io' has no attribute 'read_video'`).
   - b. `pip install -r third_party/Visual_Speech_Recognition_for_Multiple_Languages/requirements.txt mediapipe`
   - c. **Pin mediapipe and opencv:** `pip install mediapipe==0.10.21 opencv-python==4.11.0.86`.
     The repo's detector uses `mp.solutions.face_detection`, which mediapipe ≥ 0.10.30 / 1.x removed.
     0.10.21 needs numpy < 2, and opencv-python 5.x needs numpy ≥ 2, so opencv has to be pinned too.
     `pip check` should then report no broken requirements.
   - d. `pip install gdown` (for the model downloads).
   - e. **ffmpeg** on PATH (`ffmpeg -version` must work). Windows: `winget install Gyan.FFmpeg`
     (upstream's `conda install ffmpeg` is not needed).
4. **Download the models** from that repo's Model Zoo ("AutoAVSR models → LRS3"). Each is a zip
   containing a top-level folder, so extract the zip *into the parent folder*:

   | Model | Google Drive file ID | Extract zip into | Result |
   |---|---|---|---|
   | Visual-only `LRS3_V_WER19.1` (~940 MB) | `1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6` | `benchmarks/LRS3/models/` | `benchmarks/LRS3/models/LRS3_V_WER19.1/model.{pth,json}` |
   | Language model `lm_en_subword` (~200 MB) | `1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv` | `benchmarks/LRS3/language_models/` | `benchmarks/LRS3/language_models/lm_en_subword/model.{pth,json}` |

   ```bash
   gdown 1t8RHhzDTTvOQkLQhmK1LZGnXRRXOXGi6     # -> LRS3_V_WER19.1.zip
   gdown 1g31HGxJnnOwYl17b70ObFQZ1TSnPvRQv     # -> lm_en_subword.zip
   ```
   gdown 6.x has no `--fuzzy` flag, so pass the file ID, not the bit.ly / share URL.
   Manual download: http://bit.ly/40EAtyX (model) and http://bit.ly/3FE4XsV (LM).

   (Paths are relative to `third_party/Visual_Speech_Recognition_for_Multiple_Languages/`; they match
   `configs/LRS3_V_WER19.1.ini` and are also set as `MODEL_DIR` / `LM_DIR` in `transcribe.py`.)
5. **Windows: set `PYTHONUTF8=1`** before running anything from the VSR repo. Otherwise
   `pipelines/model.py` reads the token list as cp1252 and crashes with `UnicodeDecodeError`.
6. Sanity-check with the repo's own `infer.py` on a sample clip (run from the VSR repo dir):
   ```bash
   python infer.py config_filename=configs/LRS3_V_WER19.1.ini data_filename=<clip.mp4> detector=mediapipe
   ```
   then implement `_load_model()` and the inference call in `transcribe.py`. The loaded model and LM
   use about 1.2 GB of GPU memory.

## Verified run (2026-11-30, RTX 4050 Laptop 6 GB, CUDA)

The clip must be 25 fps. Webcam/phone clips often are not (`data/test/test1.mp4` was ~15 fps), so convert first:

```powershell
& "$HOME\.venvs\vocasight\Scripts\activate"
$env:PYTHONUTF8 = "1"
ffmpeg -y -i data/test/test1.mp4 -vf fps=25 -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac data/test/test1_25fps.mp4
cd third_party/Visual_Speech_Recognition_for_Multiple_Languages
python infer.py config_filename=configs/LRS3_V_WER19.1.ini data_filename=C:/Projects/vocasight/data/test/test1_25fps.mp4 detector=mediapipe
# -> hyp: HOW ARE YOU DOING TODAY
```

Timings for the 3.1 s clip (77 frames):

| Stage | Time |
|---|---|
| Whole `infer.py` command (cold) | ~21.7 s |
| Python imports (torch, mediapipe, …) | ~6.2 s (once) |
| Model + LM load to GPU | ~4.5 s (once) |
| MediaPipe landmarks (77/77 frames with a face) | ~2.1 s |
| Mouth crop + video load | ~1.4 s |
| Beam-search decode (beam 40, LM) | ~2.1 s (2.5 s first call) |
| **Per-clip inference, model already loaded** | **~5.7 s** |

So `transcribe()` should load the model once at import (as planned), so that each request
costs only the ~5.7 s of per-clip inference. Landmarks and crop are CPU-bound and take about 60% of that.

## Optional second model: USR 2.0 Huge

`engine/usr2.py` runs [USR 2.0](https://github.com/ahaliassos/usr2) next to Auto-AVSR and
`transcribe.py` combines their guesses. On our clips the pair beats either model alone. It loads by
itself when these are present (needs CUDA; both models take ~4 GB of GPU memory):

1. `git clone https://github.com/ahaliassos/usr2 third_party/usr2`
2. Download "Huge (high-resource)" (7.6 GB) from that repo's README to `models/usr2/huge.pth`.

Without them, or if it does not fit on the GPU, Auto-AVSR works alone. Turn it off with
`VSR_BIG_MODEL=0` in `.env`. The code is MIT; whether that covers the weights is not stated.

## Notes
- Input to `transcribe()` is a 25 fps mp4; `backend/main.py` converts uploads with ffmpeg.
- Weights (`*.pth`, `*.pt`) and `models/` are gitignored — never commit them.
