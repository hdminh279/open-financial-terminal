"""Local Speech-to-Text Adapter and end-to-end VoiceTranscriptionService.

Implements the Strategy/Adapter pattern (`BaseSTTAdapter` -> `FasterWhisperAdapter`)
composed with `AudioDSPProcessor` and financial domain prompting/normalization.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from backend.services.voice.contracts import (
    EmptySpeechError,
    TranscriptionResult,
    VoiceProcessingError,
)
from backend.services.voice.dsp import AudioDSPProcessor
from backend.services.voice.normalizer import (
    build_financial_initial_prompt,
    correct_transcript_with_llm,
    normalize_financial_transcript,
)

logger = logging.getLogger("backend.services.voice")

_VALID_LANGUAGES = frozenset({"auto", "vi", "en"})
_MIN_SPEECH_DURATION_S = 0.20


def _read_cgroup_cpu_limit() -> int | None:
    """Return container vCPU quota from Linux cgroups (v2/v1), or None when unrestricted."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as fh:
            parts = fh.read().strip().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass

    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as qf:
            quota = int(qf.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as pf:
            period = int(pf.read().strip())
        if quota > 0 and period > 0:
            return max(1, (quota + period - 1) // period)
    except (OSError, ValueError):
        pass

    return None


def _resolve_default_cpu_threads() -> int:
    """Choose optimal CTranslate2 CPU thread count for container or local CPU environments."""
    cgroup_cpus = _read_cgroup_cpu_limit()
    if cgroup_cpus is not None:
        # Container vCPUs (e.g. Cloud Run 2 vCPU) are already quota-bounded; avoid halving to 1 thread
        return max(1, min(4, cgroup_cpus))
    # Bare-metal host: match physical cores (logical // 2) to avoid AVX-512 Hyper-Threading contention
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class BaseSTTAdapter(ABC):
    """Abstract Strategy interface for Speech-to-Text inference backends."""

    model_size: str = "unknown"
    compute_type: str = "int8"

    @abstractmethod
    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[str, str, float]:
        """Transcribe a clean 16 kHz mono float32 waveform.

        Returns:
            Tuple of (raw_text, detected_language_code, language_probability).
        """

    def get_status(self) -> dict[str, Any]:
        """Return runtime readiness metadata for UI status polling."""
        return {
            "status": "ready",
            "model_size": self.model_size,
            "compute_type": self.compute_type,
            "is_cached_locally": True,
            "load_time_s": 0.0,
            "detail": "",
        }

    def warmup(self) -> None:
        """Optional pre-load hook to initialize the underlying STT model eagerly."""
        return None


class FasterWhisperAdapter(BaseSTTAdapter):
    """Thread-safe local CPU CTranslate2 INT8 Whisper adapter.

    Defaults to `small` INT8 with physical-core threading and greedy/low-beam
    timestamp-free decoding (<5s on dual-core laptop CPUs). Override via
    `WHISPER_MODEL_SIZE` (e.g. `large-v3-turbo` on 4+ physical-core servers).
    """

    def __init__(
        self,
        model_size: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int | None = None,
        download_root: str | None = None,
        beam_size: int | None = None,
    ) -> None:
        self.model_size = (model_size or os.getenv("WHISPER_MODEL_SIZE", "small")).strip()
        self.compute_type = (compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")).strip()
        default_threads = _resolve_default_cpu_threads()
        self.cpu_threads = int(cpu_threads or os.getenv("WHISPER_CPU_THREADS", str(default_threads)))
        default_whisper_dir = os.path.join(os.getenv("MODELS_DIR", "./models"), "whisper")
        self.download_root = download_root or os.getenv("WHISPER_MODEL_DIR") or default_whisper_dir
        self.beam_size = max(1, int(beam_size or os.getenv("WHISPER_BEAM_SIZE", "2")))
        max_concurrent = max(1, int(os.getenv("VOICE_MAX_CONCURRENT", "1")))

        self._model: Any = None
        self._load_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(max_concurrent)
        self._status: str = "cold"
        self._load_time_s: float | None = None
        self._last_error: str = ""

    def _is_cached_locally(self) -> bool:
        """Return True if a completed CTranslate2 model.bin snapshot exists for this exact model."""
        if not os.path.isdir(self.download_root):
            return False
        slug = self.model_size.replace("/", "--")
        for root, _dirs, files in os.walk(self.download_root):
            if "model.bin" not in files:
                continue
            parts = os.path.relpath(root, self.download_root).split(os.sep)
            repo_dir = parts[0] if parts else ""
            # Match exact HF repo folder suffix so 'large-v3' never falsely matches 'large-v3-turbo'
            if not (repo_dir == f"models--{slug}" or repo_dir.endswith(f"-{slug}")):
                continue
            full_path = os.path.join(root, "model.bin")
            try:
                if os.path.getsize(full_path) > 10_000_000:
                    return True
            except OSError:
                continue
        return False

    def get_status(self) -> dict[str, Any]:
        """Return current download/load readiness for GET /api/voice/status."""
        return {
            "status": self._status,
            "model_size": self.model_size,
            "compute_type": self.compute_type,
            "is_cached_locally": self._is_cached_locally(),
            "load_time_s": round(self._load_time_s, 2) if self._load_time_s is not None else None,
            "detail": self._last_error,
        }

    def warmup(self) -> None:
        """Eagerly download (if needed) and load the Whisper model into memory."""
        self._get_model()

    def _get_model(self) -> Any:
        """Lazily load and cache the WhisperModel under a double-checked lock."""
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    self._status = "loading"
                    self._last_error = ""
                    t0 = time.perf_counter()
                    try:
                        from faster_whisper import WhisperModel

                        os.makedirs(self.download_root, exist_ok=True)
                        logger.info(
                            "Loading local WhisperModel size=%s compute_type=%s cpu_threads=%d",
                            self.model_size,
                            self.compute_type,
                            self.cpu_threads,
                        )
                        self._model = WhisperModel(
                            self.model_size,
                            device="cpu",
                            compute_type=self.compute_type,
                            cpu_threads=self.cpu_threads,
                            download_root=self.download_root,
                        )
                        self._load_time_s = time.perf_counter() - t0
                        self._status = "ready"
                    except Exception as exc:
                        self._status = "error"
                        self._last_error = str(exc)
                        raise
        return self._model

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[str, str, float]:
        """Run Beam-Search + Silero-VAD Whisper decoding on a 16 kHz float32 waveform."""
        model = self._get_model()
        lang_arg = None if not language or language == "auto" else language

        try:
            with self._infer_semaphore:
                segments, info = model.transcribe(
                    samples,
                    language=lang_arg,
                    beam_size=self.beam_size,
                    best_of=1,
                    temperature=0.0,
                    without_timestamps=True,
                    vad_filter=True,
                    vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 500, "speech_pad_ms": 300},
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                    initial_prompt=initial_prompt,
                )
                parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
            raw_text = " ".join(parts).strip()
            detected_lang = str(getattr(info, "language", lang_arg or "unknown") or "unknown")
            lang_prob = float(np.clip(getattr(info, "language_probability", 1.0), 0.0, 1.0))
            return raw_text, detected_lang, lang_prob
        except Exception as exc:
            raise VoiceProcessingError(f"Local Whisper inference failed: {exc}") from exc


class VoiceTranscriptionService:
    """Orchestrates Audio DSP Front-End, local Whisper STT, and financial normalization."""

    def __init__(
        self,
        dsp_processor: AudioDSPProcessor | None = None,
        stt_adapter: BaseSTTAdapter | None = None,
        transcript_corrector: Any | None = None,
    ) -> None:
        self.dsp = dsp_processor or AudioDSPProcessor()
        self.stt = stt_adapter or FasterWhisperAdapter()
        self._transcript_corrector = transcript_corrector

    def get_status(self) -> dict[str, Any]:
        """Expose underlying STT model readiness and cache status."""
        return self.stt.get_status()

    def warmup(self) -> None:
        """Pre-load the local Whisper model before handling user traffic."""
        self.stt.warmup()

    def transcribe_bytes(self, raw_bytes: bytes, language: str = "auto") -> TranscriptionResult:
        """Decode, denoise, level, VAD-trim, transcribe, and normalize uploaded audio bytes."""
        norm_lang = (language or "auto").lower().strip()
        if norm_lang not in _VALID_LANGUAGES:
            norm_lang = "auto"

        t_start = time.perf_counter()
        processed = self.dsp.process_bytes(raw_bytes)
        dsp_ms = (time.perf_counter() - t_start) * 1000.0

        if processed.samples.size == 0 or processed.diagnostics.speech_duration_s < _MIN_SPEECH_DURATION_S:
            raise EmptySpeechError("No intelligible speech detected in the recording.")

        initial_prompt = build_financial_initial_prompt(norm_lang)

        t_stt = time.perf_counter()
        raw_text, detected_lang, lang_prob = self.stt.transcribe(
            processed.samples,
            language=None if norm_lang == "auto" else norm_lang,
            initial_prompt=initial_prompt,
        )
        stt_ms = (time.perf_counter() - t_stt) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        normalized_text = normalize_financial_transcript(raw_text)
        if not normalized_text:
            raise EmptySpeechError("Speech was detected but no transcribable words were recognized.")

        if self._transcript_corrector is not None:
            final_text = self._transcript_corrector(normalized_text)
        else:
            final_text = correct_transcript_with_llm(normalized_text)

        total_ms = (time.perf_counter() - t_start) * 1000.0

        logger.info(
            "Voice transcription completed lang=%s prob=%.2f model=%s snr=%.1f->%.1fdB dsp=%.0fms stt=%.0fms total=%.0fms",
            detected_lang,
            lang_prob,
            self.stt.model_size,
            processed.diagnostics.snr_before_db,
            processed.diagnostics.snr_after_db,
            dsp_ms,
            stt_ms,
            total_ms,
        )

        return TranscriptionResult(
            text=final_text,
            raw_text=raw_text,
            detected_language=detected_lang,
            language_probability=round(lang_prob, 4),
            model_size=self.stt.model_size,
            dsp_latency_ms=round(dsp_ms, 2),
            stt_latency_ms=round(stt_ms, 2),
            total_latency_ms=round(total_ms, 2),
            diagnostics=processed.diagnostics,
        )
