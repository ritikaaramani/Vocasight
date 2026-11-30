"""VocaSight engine: wrapper around Auto-AVSR visual speech recognition (owner: Person A)."""

from engine.transcribe import FaceNotFoundError, ModelNotReadyError, load_model, transcribe

__all__ = ["transcribe", "load_model", "FaceNotFoundError", "ModelNotReadyError"]
