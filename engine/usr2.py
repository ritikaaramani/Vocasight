"""Second lip-reading model: USR 2.0 Huge (https://github.com/ahaliassos/usr2, arXiv 2602.19316).

    BigModel(device).nbest(clip) -> {"text": log score, ...}, best first

Used by engine/transcribe.py next to Auto-AVSR; the two make different mistakes, so their guesses
are combined there. Lips only: the model could also use audio, but is never given any.
Needs third_party/usr2 (git clone) and models/usr2/huge.pth, see engine/README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
USR_REPO = REPO_ROOT / "third_party" / "usr2"
WEIGHTS = REPO_ROOT / "models" / "usr2" / "huge.pth"

# conf/model/backbone/resnet_transformer_huge.yaml
BACKBONE = dict(odim=1049, idim=512, adim=1280, aheads=16, eunits=5120, elayers=32,
                ddim=1280, dheads=16, dunits=5120, dlayers=9, gamma_init=0.1)
BEAM_SIZE = 10  # 40 was no better on our clips and 4x slower
CTC_WEIGHT = 0.1
# Top-level packages of the USR repo. Auto-AVSR's repo has its own, different `espnet`.
_PACKAGES = ("espnet", "preprocessing")


def available() -> bool:
    return USR_REPO.is_dir() and WEIGHTS.is_file()


def _import_usr() -> SimpleNamespace:
    """Import from the USR repo without touching the `espnet` that Auto-AVSR already loaded."""
    def ours(name: str) -> bool:
        return name.split(".")[0] in _PACKAGES

    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if ours(n)}
    sys.path.insert(0, str(USR_REPO))
    try:
        from espnet.asr.asr_utils import parse_hypothesis
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from preprocessing.landmarks_detector import _MediaPipeDetector
        from preprocessing.video_preprocess import VideoProcess
    finally:
        sys.path.remove(str(USR_REPO))
        for n in [n for n in sys.modules if ours(n)]:
            del sys.modules[n]
        sys.modules.update(saved)
    return SimpleNamespace(parse_hypothesis=parse_hypothesis, BatchBeamSearch=BatchBeamSearch, E2E=E2E,
                           FaceDetector=_MediaPipeDetector, VideoProcess=VideoProcess)


def _face_detector(cls):
    """The repo's face detector, given its model file as bytes: MediaPipe breaks absolute Windows paths."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

    task = (USR_REPO / "preprocessing" / "face_landmarker.task").read_bytes()
    detector = cls.__new__(cls)  # skip __init__, which opens the file by path
    detector._mp = mp
    detector._landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=task), num_faces=1, min_face_detection_confidence=0.5))
    return detector


class BigModel:
    def __init__(self, device) -> None:
        import torch

        usr = _import_usr()
        self.device = device
        self._parse = usr.parse_hypothesis
        units = (USR_REPO / "utils" / "labels" / "unigram1000_units.txt").read_text(encoding="utf-8")
        self.tokens = ["<blank>"] + [line.split()[0] for line in units.splitlines()] + ["<eos>"]

        # Weights are memory-mapped and go to the GPU in half precision (~2.3 GB instead of 7.6).
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
        # Training wrappers left prefixes on the names.
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        if any(k.startswith("model.backbone.") for k in state):
            prefix = "model.backbone."
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        with torch.device("meta"):
            model = usr.E2E(len(self.tokens), SimpleNamespace(**BACKBONE))
        model.load_state_dict(state, assign=True)
        model.encoder.frontend_a = None  # audio input, unused
        for module in model.modules():
            if hasattr(module, "pe"):
                module.pe = None  # position table was created on "meta"; rebuilt on first use
        model.eval()
        model.encoder.half()
        model.decoder.half()
        self.model = model.to(device)

        # The decoder runs in half precision, the score bookkeeping in full.
        decoder_score = model.decoder.batch_score

        def batch_score(ys, states, xs, modality):
            scores, states = decoder_score(ys, states, xs.half(), modality)
            return scores.float(), states

        model.decoder.batch_score = batch_score
        eos = len(self.tokens) - 1
        self.beam_search = usr.BatchBeamSearch(
            beam_size=BEAM_SIZE, vocab_size=len(self.tokens),
            weights={"decoder": 1 - CTC_WEIGHT, "ctc": CTC_WEIGHT},
            scorers=model.scorers(), sos=eos, eos=eos, token_list=self.tokens, pre_beam_score_key="decoder",
        )
        self.detector = _face_detector(usr.FaceDetector)
        self.cropper = usr.VideoProcess(convert_gray=False)

    def crop(self, clip: Path):
        """Mouth crops (1, T, 88, 88), or None without a usable face. CPU only."""
        import torch
        import torchvision

        frames = torchvision.io.read_video(str(clip), pts_unit="sec")[0].numpy()
        mouths = self.cropper(frames, self.detector(frames))
        if mouths is None:
            return None
        gray = torch.from_numpy(mouths).float() @ torch.tensor([0.2989, 0.587, 0.114]) / 255
        return ((gray[:, 4:92, 4:92] - 0.421) / 0.165).unsqueeze(0)

    def nbest(self, crops, n: int) -> list[tuple[str, float]]:
        import torch

        with torch.inference_mode():
            feats = self.model.encoder(xs_v=crops.half().to(self.device)).float().squeeze(0)
            hyps = self.beam_search(x=feats, modality="v")
        out = []
        for h in hyps[:n]:  # best first
            text, _, _, score = self._parse(h.asdict(), self.tokens)
            out.append((" ".join(text.replace("▁", " ").replace("<eos>", "").split()), float(score)))
        return out
