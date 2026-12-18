"""Unit tests for the deterministic Audio DSP Front-End (backend/services/voice/dsp.py).

Uses purely synthetic deterministic waveforms (sine tones, speech-like modulated bursts,
50 Hz AC hum, white noise, and in-memory WAV buffers) so tests run 100% offline.
"""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from backend.services.voice.contracts import AudioDecodeError, AudioTooLongError
from backend.services.voice.dsp import AudioDSPConfig, AudioDSPProcessor


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Encode float32 [-1, 1] samples into standard 16-bit PCM WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _synthetic_speech_burst(sr: int = 16000, duration_s: float = 2.0) -> np.ndarray:
    """Synthesize a speech-like multi-formant signal surrounded by leading/trailing silence."""
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    start = duration_s * 0.25
    end = duration_s * 0.75
    span = max(end - start, 1e-6)
    envelope = np.zeros_like(t)
    mask = (t >= start) & (t <= end)
    envelope[mask] = 0.5 * (1.0 - np.cos(2.0 * np.pi * (t[mask] - start) / span))
    voice = (
        0.5 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1320.0 * t)
    )
    return (0.4 * envelope * voice).astype(np.float32)


def test_remove_dc_and_highpass_attenuates_50hz_hum_and_preserves_speech() -> None:
    """Verify DC bias + 50 Hz mains hum are strongly attenuated while 1000 Hz tone survives."""
    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    dc_bias = 0.25
    hum_50hz = 0.40 * np.sin(2.0 * np.pi * 50.0 * t)
    speech_1khz = 0.30 * np.sin(2.0 * np.pi * 1000.0 * t)
    signal = (dc_bias + hum_50hz + speech_1khz).astype(np.float32)

    dsp = AudioDSPProcessor()
    filtered = dsp.remove_dc_and_highpass(signal, sr)

    assert abs(float(np.mean(filtered))) < 1e-3

    # Compare FFT magnitudes at 50 Hz vs 1000 Hz
    spec_before = np.abs(np.fft.rfft(signal))
    spec_after = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / sr)

    idx_50 = int(np.argmin(np.abs(freqs - 50.0)))
    idx_1000 = int(np.argmin(np.abs(freqs - 1000.0)))

    hum_attenuation_db = 20.0 * np.log10((spec_before[idx_50] + 1e-12) / (spec_after[idx_50] + 1e-12))
    speech_ratio = spec_after[idx_1000] / (spec_before[idx_1000] + 1e-12)

    assert hum_attenuation_db > 12.0
    assert speech_ratio > 0.95


def test_spectral_denoise_improves_snr_on_noisy_speech() -> None:
    """Verify adaptive STFT soft-Wiener denoising measurably improves SNR on noisy audio."""
    rng = np.random.default_rng(42)
    sr = 16000
    clean = _synthetic_speech_burst(sr=sr, duration_s=2.4)
    noise = (0.04 * rng.standard_normal(clean.size)).astype(np.float32)
    noisy = clean + noise

    dsp = AudioDSPProcessor()
    snr_before = dsp.estimate_snr_db(noisy, sr)
    denoised = dsp.spectral_denoise(noisy, sr)
    snr_after = dsp.estimate_snr_db(denoised, sr)

    assert denoised.shape == noisy.shape
    assert denoised.dtype == np.float32
    assert snr_after > snr_before + 3.0


def test_agc_boosts_quiet_laptop_mic_and_limiter_tames_hot_headset_mic() -> None:
    """Verify AGC raises quiet speech toward -20 dBFS and soft limiter prevents hard clipping."""
    sr = 16000
    dsp = AudioDSPProcessor()

    # Quiet laptop microphone (~-38 dBFS)
    quiet = _synthetic_speech_burst(sr=sr, duration_s=2.0) * 0.05
    boosted = dsp.apply_agc_and_limiter(quiet, sr)
    rms_before = float(np.sqrt(np.mean(quiet**2)))
    rms_after = float(np.sqrt(np.mean(boosted**2)))
    assert rms_after > rms_before * 4.0
    assert float(np.max(np.abs(boosted))) < 0.95

    # Hot close-talk headset microphone with severe peaks
    hot = _synthetic_speech_burst(sr=sr, duration_s=2.0) * 6.0
    tamed = dsp.apply_agc_and_limiter(hot, sr)
    assert float(np.max(np.abs(tamed))) <= 0.92
    assert np.all(np.isfinite(tamed))

    # Pure digital silence must remain silent (no noise amplification)
    silence = np.zeros(sr, dtype=np.float32)
    out_silence = dsp.apply_agc_and_limiter(silence, sr)
    assert float(np.max(np.abs(out_silence))) == 0.0


def test_trim_silence_strips_dead_air_and_rejects_pure_silence() -> None:
    """Verify energy VAD trims leading/trailing silence with margins and drops empty silence."""
    sr = 16000
    dsp = AudioDSPProcessor()

    # 1.2s silence + 0.6s speech + 1.2s silence = 3.0s total
    speech = _synthetic_speech_burst(sr=sr, duration_s=0.6)
    padded = np.concatenate(
        [
            np.zeros(int(sr * 1.2), dtype=np.float32),
            speech,
            np.zeros(int(sr * 1.2), dtype=np.float32),
        ]
    )
    trimmed, ratio = dsp.trim_silence(padded, sr)
    assert trimmed.size < padded.size * 0.65
    assert trimmed.size >= int(sr * 0.5)
    assert 0.05 < ratio < 0.5

    empty, zero_ratio = dsp.trim_silence(np.zeros(sr, dtype=np.float32), sr)
    assert empty.size == 0
    assert zero_ratio == 0.0


def test_continuous_speech_without_silence_gap_is_never_deleted() -> None:
    """Regression test: continuous speech with zero dead-air must survive spectral denoise & VAD."""
    sr = 16000
    t = np.arange(int(sr * 2.0), dtype=np.float64) / sr
    # Continuous multi-harmonic speech-like waveform spanning the entire 2.0s clip
    continuous = (0.25 * np.sin(2.0 * np.pi * 260.0 * t) + 0.15 * np.sin(2.0 * np.pi * 820.0 * t)).astype(np.float32)

    dsp = AudioDSPProcessor()
    processed = dsp.process_waveform(continuous, sr)

    assert processed.diagnostics.speech_duration_s >= 1.9
    assert processed.diagnostics.speech_ratio >= 0.95
    assert processed.samples.size >= int(sr * 1.9)


def test_pyav_decode_resamples_44100hz_stereo_wav_to_16khz_mono() -> None:
    """Verify in-memory PyAV decoding resamples 44.1 kHz stereo WAV to 16 kHz mono float32."""
    sr_in = 44100
    t = np.arange(sr_in, dtype=np.float64) / sr_in
    mono = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.column_stack([mono, mono]).reshape(-1)
    wav_bytes = _make_wav_bytes(stereo, sample_rate=sr_in, channels=2)

    dsp = AudioDSPProcessor()
    decoded = dsp.decode_audio_bytes(wav_bytes)

    assert decoded.ndim == 1
    assert decoded.dtype == np.float32
    # 1.0s at 16 kHz (~16,000 samples, allowing small resampler filter tail)
    assert 15500 <= decoded.size <= 16500


def test_decode_audio_bytes_rejects_empty_corrupted_and_oversized_duration() -> None:
    """Verify defensive guards reject empty, invalid, and excessively long audio payloads."""
    dsp = AudioDSPProcessor(AudioDSPConfig(max_duration_s=2.0))

    with pytest.raises(AudioDecodeError):
        dsp.decode_audio_bytes(b"")

    with pytest.raises(AudioDecodeError):
        dsp.decode_audio_bytes(b"not-a-valid-audio-container-payload")

    # 3.0s WAV exceeds configured 2.0s ceiling
    long_wav = _make_wav_bytes(np.zeros(16000 * 3, dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioTooLongError):
        dsp.decode_audio_bytes(long_wav)


def test_process_bytes_end_to_end_returns_structured_diagnostics() -> None:
    """Verify full process_bytes pipeline produces clean speech and valid AudioDiagnostics."""
    rng = np.random.default_rng(7)
    clean = _synthetic_speech_burst(sr=16000, duration_s=2.0)
    noisy = clean + (0.025 * rng.standard_normal(clean.size)).astype(np.float32)
    wav_bytes = _make_wav_bytes(noisy, sample_rate=16000)

    dsp = AudioDSPProcessor()
    processed = dsp.process_bytes(wav_bytes)

    assert processed.sample_rate == 16000
    assert processed.samples.size > 0
    assert processed.diagnostics.snr_after_db >= processed.diagnostics.snr_before_db
    assert processed.diagnostics.original_duration_s == pytest.approx(2.0, abs=0.05)
    assert processed.diagnostics.speech_duration_s > 0.3
