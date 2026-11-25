"""Video/audio ingestion: transcribe, then segment by time.

Uses faster-whisper (the same library proven in the agent-voice-pipeline
project) with the tiny model on CPU. Transcription is the one genuinely
expensive step in this project, so it is isolated here and imported lazily —
document-only users never pay for it.
"""

from __future__ import annotations

from pathlib import Path

from .segmentation import TimedText

_WHISPER_MODEL = None


def _load_model(model_size: str = "tiny"):
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def transcribe(path: Path, model_size: str = "tiny") -> list[TimedText]:
    """Transcribe a media file into timed utterances (seconds)."""
    model = _load_model(model_size)
    segments, _info = model.transcribe(str(path), beam_size=1)
    return [
        TimedText(start=float(s.start), end=float(s.end), text=s.text)
        for s in segments
        if s.text.strip()
    ]
