"""Voice Speech-to-Text API route (`POST /api/voice/transcribe`).

Accepts browser microphone recordings, enforces payload size/type guardrails,
offloads CPU-bound DSP + local Whisper inference to a worker thread, and returns
clean financial text alongside acoustic SNR/latency diagnostics.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from backend.deps import get_voice_service
from backend.security import is_production_env
from backend.services.voice import (
    AudioDecodeError,
    AudioTooLongError,
    EmptySpeechError,
    VoiceProcessingError,
    VoiceTranscriptionService,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Voice"])

MAX_AUDIO_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (~10 min Opus or ~5 min WAV)
_ALLOWED_MIME_PREFIXES = ("audio/", "video/webm", "application/ogg", "application/octet-stream")


class VoiceStatusResponse(BaseModel):
    """Runtime readiness payload for GET /api/voice/status."""

    status: Literal["cold", "loading", "ready", "error"]
    model_size: str
    compute_type: str
    is_cached_locally: bool
    load_time_s: float | None = None
    detail: str = ""


class VoiceTranscribeResponse(BaseModel):
    """Structured response for POST /api/voice/transcribe."""

    text: str = Field(..., description="Normalized financial transcript ready for chat input.")
    raw_text: str = Field(..., description="Unmodified Whisper output before financial normalization.")
    detected_language: str = Field(..., description="ISO language code detected or forced.")
    language_probability: float = Field(..., ge=0.0, le=1.0)
    model_size: str = Field(..., description="Local Whisper model identifier.")
    dsp_latency_ms: float = Field(..., ge=0.0)
    stt_latency_ms: float = Field(..., ge=0.0)
    total_latency_ms: float = Field(..., ge=0.0)
    snr_before_db: float = Field(..., description="Estimated SNR (dB) before DSP denoising.")
    snr_after_db: float = Field(..., description="Estimated SNR (dB) after DSP denoising.")
    speech_duration_s: float = Field(..., ge=0.0, description="Duration of active speech after VAD trim.")
    speech_ratio: float = Field(..., ge=0.0, le=1.0)


@router.get("/voice/status", response_model=VoiceStatusResponse)
def get_voice_status(
    service: VoiceTranscriptionService = Depends(get_voice_service),
) -> VoiceStatusResponse:
    """Return local Whisper model readiness (cold/loading/ready/error) without blocking."""
    info = service.get_status()
    raw_detail = str(info.get("detail", ""))
    safe_detail = "Voice model failed to initialize." if (raw_detail and is_production_env()) else raw_detail
    return VoiceStatusResponse(
        status=info.get("status", "cold"),
        model_size=str(info.get("model_size", "unknown")),
        compute_type=str(info.get("compute_type", "int8")),
        is_cached_locally=bool(info.get("is_cached_locally", False)),
        load_time_s=info.get("load_time_s"),
        detail=safe_detail,
    )


@router.post("/voice/transcribe", response_model=VoiceTranscribeResponse)
async def transcribe_voice(
    audio: UploadFile = File(...),
    language: Literal["auto", "vi", "en"] = Form(default="auto"),
    service: VoiceTranscriptionService = Depends(get_voice_service),
) -> VoiceTranscribeResponse:
    """Enhance and transcribe a short browser voice query using local DSP + Whisper."""
    content_type = (audio.content_type or "application/octet-stream").split(";")[0].strip().lower()
    if content_type and not any(content_type.startswith(prefix) for prefix in _ALLOWED_MIME_PREFIXES):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio content type: {content_type}",
        )

    # Read with +1 byte sentinel so oversized uploads fail fast without buffering unbounded RAM
    raw_bytes = await audio.read(MAX_AUDIO_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )
    if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Audio payload exceeds the 10 MB limit.",
        )

    try:
        result = await asyncio.to_thread(service.transcribe_bytes, raw_bytes, language)
    except EmptySpeechError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (AudioDecodeError, AudioTooLongError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except VoiceProcessingError as exc:
        logger.error("Voice transcription failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Voice transcription engine encountered an error.",
        ) from exc

    return VoiceTranscribeResponse(
        text=result.text,
        raw_text=result.raw_text,
        detected_language=result.detected_language,
        language_probability=result.language_probability,
        model_size=result.model_size,
        dsp_latency_ms=result.dsp_latency_ms,
        stt_latency_ms=result.stt_latency_ms,
        total_latency_ms=result.total_latency_ms,
        snr_before_db=result.diagnostics.snr_before_db,
        snr_after_db=result.diagnostics.snr_after_db,
        speech_duration_s=result.diagnostics.speech_duration_s,
        speech_ratio=result.diagnostics.speech_ratio,
    )
