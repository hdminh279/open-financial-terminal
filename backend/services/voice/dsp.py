"""Deterministic Audio Digital Signal Processing (DSP) Front-End.

Transforms arbitrary browser microphone recordings (WebM/Opus, Ogg, MP4, WAV) into
a clean 16 kHz mono float32 waveform optimized for Whisper ASR across noisy
environments and varying microphone sensitivities (headset vs. laptop mic):

1. In-memory PyAV decode & resample -> 16 kHz mono float32 (with anti-bomb duration cap)
2. DC offset removal + zero-phase 2nd-order Butterworth 80 Hz high-pass filter
3. Adaptive STFT Soft-Wiener spectral denoising (with temporal gain smoothing)
4. Active-speech RMS Automatic Gain Control (-20 dBFS target) + tanh soft peak limiter
5. Adaptive energy VAD trimming with safety margins + before/after SNR measurement
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft

from backend.services.voice.contracts import (
    AudioDecodeError,
    AudioDiagnostics,
    AudioTooLongError,
    ProcessedAudio,
)

_EPS = 1e-10


@dataclass(frozen=True)
class AudioDSPConfig:
    """Tunable parameters for the deterministic audio DSP pipeline."""

    target_sample_rate: int = 16000
    max_duration_s: float = 60.0
    highpass_cutoff_hz: float = 80.0
    highpass_order: int = 2
    stft_nperseg: int = 512
    stft_noverlap: int = 384
    noise_percentile: float = 15.0
    snr_denoise_threshold_db: float = 18.0
    wiener_alpha: float = 0.85
    wiener_gain_floor: float = 0.25
    target_rms_dbfs: float = -20.0
    max_agc_gain_db: float = 24.0
    limiter_ceiling_dbfs: float = -1.0
    vad_frame_ms: int = 20
    vad_margin_multiplier: float = 1.8
    vad_min_rms: float = 0.008
    vad_pad_ms: int = 250


class AudioDSPProcessor:
    """Stateless, thread-safe DSP front-end for speech enhancement before ASR."""

    def __init__(self, config: AudioDSPConfig | None = None) -> None:
        self.config = config or AudioDSPConfig()

    def process_bytes(self, raw_bytes: bytes) -> ProcessedAudio:
        """Decode raw container bytes and run the full enhancement pipeline."""
        samples = self.decode_audio_bytes(raw_bytes)
        return self.process_waveform(samples, self.config.target_sample_rate)

    def decode_audio_bytes(self, raw_bytes: bytes) -> np.ndarray:
        """Decode compressed or PCM audio bytes in-memory to 16 kHz mono float32.

        Uses PyAV (bundled FFmpeg libraries) with a strict frame-level duration cap
        so crafted compressed payloads cannot trigger memory exhaustion.
        """
        if not raw_bytes:
            raise AudioDecodeError("Audio payload is empty.")

        try:
            import av  # Lazy import keeps module importable without heavy C init
        except ImportError as exc:  # pragma: no cover - guarded by dependency spec
            raise AudioDecodeError("PyAV audio decoder is unavailable.") from exc

        target_sr = self.config.target_sample_rate
        max_samples = int(target_sr * self.config.max_duration_s)
        chunks: list[np.ndarray] = []
        total_samples = 0

        try:
            with av.open(io.BytesIO(raw_bytes), mode="r") as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise AudioDecodeError("No audio stream found in uploaded payload.")
                stream = audio_streams[0]
                resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

                for frame in container.decode(stream):
                    for resampled in resampler.resample(frame):
                        arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if arr.size == 0:
                            continue
                        total_samples += arr.size
                        if total_samples > max_samples:
                            raise AudioTooLongError(
                                f"Audio exceeds maximum allowed duration of {self.config.max_duration_s:.0f}s."
                            )
                        chunks.append(arr.copy())

                # Flush resampler tail samples
                for resampled in resampler.resample(None):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                    if arr.size > 0:
                        total_samples += arr.size
                        if total_samples > max_samples:
                            raise AudioTooLongError(
                                f"Audio exceeds maximum allowed duration of {self.config.max_duration_s:.0f}s."
                            )
                        chunks.append(arr.copy())
        except (AudioDecodeError, AudioTooLongError):
            raise
        except Exception as exc:
            raise AudioDecodeError(f"Failed to decode audio payload: {exc}") from exc

        if not chunks:
            raise AudioDecodeError("Decoded audio stream contains zero samples.")

        waveform = np.concatenate(chunks).astype(np.float32, copy=False)
        return np.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0)

    def process_waveform(self, samples: np.ndarray, sample_rate: int | None = None) -> ProcessedAudio:
        """Execute deterministic DSP stages on a 1D float32 waveform."""
        sr = sample_rate or self.config.target_sample_rate
        if samples.ndim != 1:
            samples = np.mean(samples, axis=0) if samples.ndim == 2 else samples.reshape(-1)
        x = np.nan_to_num(samples.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)

        if x.size == 0:
            raise AudioDecodeError("Audio waveform is empty.")

        original_duration_s = float(x.size / sr)
        if original_duration_s > self.config.max_duration_s:
            raise AudioTooLongError(
                f"Audio duration ({original_duration_s:.1f}s) exceeds limit ({self.config.max_duration_s:.0f}s)."
            )

        clipped_samples = int(np.sum(np.abs(x) >= 0.999))
        rms_before_dbfs = self._compute_rms_dbfs(x)
        snr_before_db = self.estimate_snr_db(x, sr)

        # Stage 1: DC offset removal + zero-phase high-pass filter (80 Hz)
        hp = self.remove_dc_and_highpass(x, sr)

        # Stage 2: SNR-gated adaptive STFT Soft-Wiener spectral denoising
        # Skip spectral subtraction when audio is already clean (>= 18 dB) to preserve consonant clarity
        if snr_before_db < self.config.snr_denoise_threshold_db:
            denoised = self.spectral_denoise(hp, sr)
        else:
            denoised = hp

        # Measure post-denoise SNR before AGC/trimming for apples-to-apples comparison
        snr_after_db = self.estimate_snr_db(denoised, sr)

        # Stage 3: Active-speech RMS Automatic Gain Control + soft peak limiter
        leveled = self.apply_agc_and_limiter(denoised, sr)

        # Stage 4: Adaptive energy VAD trimming with safety margins
        trimmed, speech_ratio = self.trim_silence(leveled, sr)
        speech_duration_s = float(trimmed.size / sr)
        rms_after_dbfs = self._compute_rms_dbfs(trimmed) if trimmed.size > 0 else -100.0

        diagnostics = AudioDiagnostics(
            sample_rate=sr,
            original_duration_s=round(original_duration_s, 3),
            speech_duration_s=round(speech_duration_s, 3),
            snr_before_db=round(snr_before_db, 2),
            snr_after_db=round(snr_after_db, 2),
            rms_before_dbfs=round(rms_before_dbfs, 2),
            rms_after_dbfs=round(rms_after_dbfs, 2),
            speech_ratio=round(speech_ratio, 3),
            clipped_samples=clipped_samples,
        )
        return ProcessedAudio(samples=trimmed, sample_rate=sr, diagnostics=diagnostics)

    def remove_dc_and_highpass(self, samples: np.ndarray, sr: int) -> np.ndarray:
        """Remove DC bias and attenuate sub-80 Hz rumble using a zero-phase Butterworth filter."""
        centered = samples - float(np.mean(samples))
        nyquist = 0.5 * sr
        norm_cutoff = self.config.highpass_cutoff_hz / nyquist
        if norm_cutoff <= 0.0 or norm_cutoff >= 1.0 or centered.size < 32:
            return centered.astype(np.float32, copy=False)

        sos = butter(self.config.highpass_order, norm_cutoff, btype="highpass", output="sos")
        filtered = sosfiltfilt(sos, centered)
        return np.asarray(filtered, dtype=np.float32)

    def _frame_rms(self, samples: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Slice samples into non-overlapping VAD frames and return (frame_rms, frame_len)."""
        frame_len = max(1, int(sr * (self.config.vad_frame_ms / 1000.0)))
        num_frames = samples.size // frame_len
        if num_frames < 2:
            return np.zeros(0, dtype=np.float64), frame_len
        frames = samples[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + _EPS)
        return frame_rms, frame_len

    def estimate_snr_db(self, samples: np.ndarray, sr: int) -> float:
        """Estimate posterior SNR (dB) via 20 ms frame energy percentiles (90th vs 15th)."""
        frame_rms, _ = self._frame_rms(samples, sr)
        if frame_rms.size < 2:
            return 0.0

        frame_power = frame_rms**2 + _EPS
        noise_power = float(np.percentile(frame_power, self.config.noise_percentile))
        signal_power = float(np.percentile(frame_power, 90.0))

        ratio = max(1.0, signal_power / max(noise_power, _EPS))
        return float(np.clip(10.0 * np.log10(ratio), 0.0, 60.0))

    def spectral_denoise(self, samples: np.ndarray, sr: int) -> np.ndarray:
        """Apply adaptive STFT soft-Wiener gating with temporal gain smoothing."""
        nperseg = min(self.config.stft_nperseg, samples.size)
        if nperseg < 64:
            return samples.astype(np.float32, copy=False)

        noverlap = min(self.config.stft_noverlap, nperseg - 1)
        _, _, zxx = stft(samples, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
        power = np.abs(zxx) ** 2

        if power.shape[1] < 4:
            return samples.astype(np.float32, copy=False)

        # Estimate stationary background noise PSD from the quietest frames
        frame_energy = np.mean(power, axis=0)
        n_noise_frames = max(1, int(np.ceil(power.shape[1] * (self.config.noise_percentile / 100.0))))
        noise_indices = np.argpartition(frame_energy, n_noise_frames - 1)[:n_noise_frames]
        noise_psd = np.mean(power[:, noise_indices], axis=1, keepdims=True)

        # Speech-safety guard: if the clip has almost no silence gap (continuous speech),
        # the quietest 15% frames are active speech rather than stationary noise.
        noise_frame_energy = float(np.mean(frame_energy[noise_indices]))
        speech_frame_energy = float(np.percentile(frame_energy, 90.0))
        if speech_frame_energy <= _EPS or (noise_frame_energy / speech_frame_energy) > 0.35:
            return samples.astype(np.float32, copy=False)

        # Soft-Wiener spectral gain with floor to suppress musical noise artifacts
        gain = 1.0 - self.config.wiener_alpha * (noise_psd / (power + _EPS))
        gain = np.clip(gain, self.config.wiener_gain_floor, 1.0)

        # Lightweight 3-frame temporal smoothing [0.25, 0.5, 0.25] prevents gain chatter
        smoothed_gain = gain.copy()
        smoothed_gain[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]

        _, reconstructed = istft(
            zxx * smoothed_gain,
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
        )
        reconstructed = reconstructed[: samples.size]
        if reconstructed.size < samples.size:
            reconstructed = np.pad(reconstructed, (0, samples.size - reconstructed.size))
        return np.asarray(reconstructed, dtype=np.float32)

    def apply_agc_and_limiter(self, samples: np.ndarray, sr: int) -> np.ndarray:
        """Normalize active speech to target -20 dBFS and apply a tanh soft peak limiter."""
        frame_rms, _ = self._frame_rms(samples, sr)
        if frame_rms.size >= 2:
            active_cut = float(np.percentile(frame_rms, 60.0))
            active_rms = float(np.mean(frame_rms[frame_rms >= active_cut]))
        else:
            active_rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2) + _EPS))

        if active_rms < 1e-4:
            # Pure digital silence: avoid amplifying quantization noise
            return samples.astype(np.float32, copy=False)

        target_rms = 10.0 ** (self.config.target_rms_dbfs / 20.0)
        max_gain = 10.0 ** (self.config.max_agc_gain_db / 20.0)
        gain = float(np.clip(target_rms / active_rms, 0.1, max_gain))
        scaled = samples.astype(np.float64) * gain

        # Smooth knee + tanh ceiling prevents hard clipping on close-talk headset mics
        ceiling = 10.0 ** (self.config.limiter_ceiling_dbfs / 20.0)
        knee = 0.75 * ceiling
        abs_s = np.abs(scaled)
        over = abs_s > knee
        if np.any(over):
            headroom = ceiling - knee
            compressed = knee + headroom * np.tanh((abs_s[over] - knee) / max(headroom, _EPS))
            scaled[over] = np.sign(scaled[over]) * compressed

        return np.asarray(scaled, dtype=np.float32)

    def trim_silence(self, samples: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
        """Trim leading and trailing silence using an adaptive energy VAD with safety margins."""
        frame_rms, frame_len = self._frame_rms(samples, sr)
        num_frames = frame_rms.size
        if num_frames < 2:
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2) + _EPS))
            if rms < self.config.vad_min_rms:
                return np.zeros(0, dtype=np.float32), 0.0
            return samples.astype(np.float32, copy=False), 1.0

        peak_rms = float(np.percentile(frame_rms, 95.0))
        if peak_rms < self.config.vad_min_rms:
            return np.zeros(0, dtype=np.float32), 0.0

        noise_floor = float(np.percentile(frame_rms, 10.0))
        # Cap threshold at 40% of peak_rms so continuous speech with no silence gap is never deleted
        adaptive_thresh = max(noise_floor * self.config.vad_margin_multiplier, self.config.vad_min_rms)
        threshold = min(adaptive_thresh, peak_rms * 0.40)
        active = frame_rms > threshold

        speech_ratio = float(np.mean(active))
        active_indices = np.flatnonzero(active)
        if active_indices.size == 0:
            return np.zeros(0, dtype=np.float32), 0.0

        pad_frames = max(1, int(np.ceil(self.config.vad_pad_ms / self.config.vad_frame_ms)))
        start_frame = max(0, int(active_indices[0]) - pad_frames)
        end_frame = min(num_frames, int(active_indices[-1]) + 1 + pad_frames)

        start_sample = start_frame * frame_len
        end_sample = min(samples.size, end_frame * frame_len)
        return samples[start_sample:end_sample].astype(np.float32, copy=False), speech_ratio

    @staticmethod
    def _compute_rms_dbfs(samples: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2) + _EPS))
        return float(np.clip(20.0 * np.log10(max(rms, 1e-5)), -100.0, 0.0))
