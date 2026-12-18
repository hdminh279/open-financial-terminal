"""Voice DSP Front-End and Local Speech-to-Text service package."""

from backend.services.voice.contracts import (
    AudioDecodeError,
    AudioDiagnostics,
    AudioTooLongError,
    EmptySpeechError,
    ProcessedAudio,
    TranscriptionResult,
    VoiceProcessingError,
)
from backend.services.voice.dsp import AudioDSPConfig, AudioDSPProcessor
from backend.services.voice.normalizer import (
    build_financial_initial_prompt,
    correct_transcript_with_llm,
    normalize_financial_transcript,
)
from backend.services.voice.stt import (
    BaseSTTAdapter,
    FasterWhisperAdapter,
    VoiceTranscriptionService,
)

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
