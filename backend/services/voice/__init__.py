"""Voice DSP Front-End and Local Speech-to-Text service package."""

from importlib import import_module
from typing import Any

from backend.services.voice.contracts import (
    AudioDecodeError,
    AudioDiagnostics,
    AudioTooLongError,
    EmptySpeechError,
    ProcessedAudio,
    TranscriptionResult,
    VoiceProcessingError,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AudioDSPConfig": ("backend.services.voice.dsp", "AudioDSPConfig"),
    "AudioDSPProcessor": ("backend.services.voice.dsp", "AudioDSPProcessor"),
    "build_financial_initial_prompt": ("backend.services.voice.normalizer", "build_financial_initial_prompt"),
    "correct_transcript_with_llm": ("backend.services.voice.normalizer", "correct_transcript_with_llm"),
    "normalize_financial_transcript": ("backend.services.voice.normalizer", "normalize_financial_transcript"),
    "BaseSTTAdapter": ("backend.services.voice.stt", "BaseSTTAdapter"),
    "FasterWhisperAdapter": ("backend.services.voice.stt", "FasterWhisperAdapter"),
    "VoiceTranscriptionService": ("backend.services.voice.stt", "VoiceTranscriptionService"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "AudioDSPConfig",
    "AudioDSPProcessor",
    "AudioDecodeError",
    "AudioDiagnostics",
    "AudioTooLongError",
    "BaseSTTAdapter",
    "EmptySpeechError",
    "FasterWhisperAdapter",
    "ProcessedAudio",
    "TranscriptionResult",
    "VoiceProcessingError",
    "VoiceTranscriptionService",
    "build_financial_initial_prompt",
    "correct_transcript_with_llm",
    "normalize_financial_transcript",
]
