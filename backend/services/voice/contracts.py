"""Domain contracts and exceptions for the Voice DSP and Speech-to-Text service."""

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class VoiceProcessingError(Exception):
    """Base exception for voice decoding, DSP preprocessing, or STT inference failures."""


class AudioDecodeError(VoiceProcessingError):
    """Raised when uploaded audio bytes cannot be decoded into a valid PCM waveform."""


class AudioTooLongError(VoiceProcessingError):
    """Raised when decoded audio exceeds the configured maximum duration limit."""


class EmptySpeechError(VoiceProcessingError):
    """Raised when no intelligible speech signal is detected above the noise floor."""


class AudioDiagnostics(BaseModel):
    """Objective acoustic quality telemetry measured across the DSP front-end."""

    model_config = ConfigDict(frozen=True)

    sample_rate: int = Field(default=16000, ge=8000)
    original_duration_s: float = Field(ge=0.0)
    speech_duration_s: float = Field(ge=0.0)
    snr_before_db: float
    snr_after_db: float
    rms_before_dbfs: float
    rms_after_dbfs: float
    speech_ratio: float = Field(ge=0.0, le=1.0)
    clipped_samples: int = Field(ge=0)


@dataclass(frozen=True)
class ProcessedAudio:
    """Clean 16 kHz mono float32 waveform and acoustic diagnostics ready for ASR."""

    samples: np.ndarray
    sample_rate: int
    diagnostics: AudioDiagnostics


class TranscriptionResult(BaseModel):
    """End-to-end result of DSP preprocessing, local STT inference, and financial normalization."""

    model_config = ConfigDict(frozen=True)

    text: str
    raw_text: str
    detected_language: str
    language_probability: float = Field(ge=0.0, le=1.0)
    model_size: str
    dsp_latency_ms: float = Field(ge=0.0)
    stt_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)
    diagnostics: AudioDiagnostics
