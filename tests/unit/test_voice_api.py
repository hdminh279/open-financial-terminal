"""Unit tests for Financial Domain Prompting, VoiceTranscriptionService, and /api/voice/transcribe."""

from __future__ import annotations

import io
import wave
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.deps import get_voice_service
from backend.main import app
from backend.security import reset_rate_limiters
from backend.services.voice import (
    BaseSTTAdapter,
    EmptySpeechError,
    FasterWhisperAdapter,
    VoiceTranscriptionService,
    build_financial_initial_prompt,
    correct_transcript_with_llm,
    normalize_financial_transcript,
)


class _StubSTTAdapter(BaseSTTAdapter):
    """Deterministic offline STT adapter stub for unit testing."""

    model_size = "large-v3-turbo-stub"

    def __init__(self, text: str = "So sánh doanh thu a a p l và f p t 10 k fy 2024", lang: str = "vi") -> None:
        self.text = text
        self.lang = lang
        self.calls: list[dict[str, object]] = []

    def transcribe(
        self,
        samples: np.ndarray,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[str, str, float]:
        self.calls.append(
            {
                "num_samples": int(samples.size),
                "language": language,
                "initial_prompt": initial_prompt,
            }
        )
        return self.text, self.lang, 0.97


def _make_speech_wav(duration_s: float = 1.6, silent: bool = False) -> bytes:
    sr = 16000
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    if silent:
        sig = np.zeros_like(t, dtype=np.float32)
    else:
        env = ((t >= 0.25) & (t <= duration_s - 0.25)).astype(np.float64)
        sig = (0.3 * env * (np.sin(2 * np.pi * 300 * t) + 0.5 * np.sin(2 * np.pi * 900 * t))).astype(np.float32)

    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _clean_limiters(monkeypatch: pytest.MonkeyPatch):
    reset_rate_limiters()
    # Keep unit tests 100% offline even when local .env contains a live DEEPSEEK_API_KEY
    monkeypatch.setenv("VOICE_LLM_CORRECTION", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    yield
    reset_rate_limiters()


def test_build_financial_initial_prompt_includes_us_and_vn_entities() -> None:
    """Verify dynamic initial_prompt pulls real US + VN tickers and current rolling year window."""
    prompt_auto = build_financial_initial_prompt("auto")
    current_year = str(datetime.now(UTC).year)

    assert "10-K" in prompt_auto
    assert "EBITDA" in prompt_auto
    assert "VN30" in prompt_auto
    assert "SEC EDGAR" in prompt_auto
    assert current_year in prompt_auto
    assert "AAPL" in prompt_auto
    assert "FPT" in prompt_auto
    assert len(prompt_auto) < 500


def test_normalize_financial_transcript_fixes_spoken_terms_and_tickers() -> None:
    """Verify structural financial syntax and dynamically generated catalog ticker regexes."""
    raw = "So sánh doanh thu t s m và f p t trong báo cáo 10 k và b c t c v n 30 fy 2024 , e b i t d a ."
    normalized = normalize_financial_transcript(raw)
    assert normalized == "So sánh doanh thu TSM và FPT trong báo cáo 10-K và BCTC VN30 FY2024, EBITDA."


def test_correct_transcript_with_llm_fixes_phonetic_slips_and_guards_hallucinations() -> None:
    """Verify LLM post-correction applies clean fixes, rejects runaway output, and falls back offline."""

    class _FakeResp:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeLLM:
        def __init__(self, output: str) -> None:
            self.output = output

        def generate(self, messages, temperature=0.0, max_tokens=200):
            return _FakeResp(self.output)

    raw = "Phân tích Rùi Do Chội Cung ứng trong báo cáo 10 k của Apple và TSMC."
    fixed = correct_transcript_with_llm(
        raw,
        llm_adapter=_FakeLLM("Phân tích rủi ro chuỗi cung ứng trong báo cáo 10-K của Apple và TSMC."),
    )
    assert fixed == "Phân tích rủi ro chuỗi cung ứng trong báo cáo 10-K của Apple và TSMC."

    # Guardrail: runaway LLM answer (>1.8x length) must be rejected in favor of baseline
    runaway = correct_transcript_with_llm(
        raw,
        llm_adapter=_FakeLLM("Apple and TSMC face numerous supply chain risks including geopolitical tension... " * 5),
    )
    assert runaway == raw

    # Offline fallback when DEEPSEEK_API_KEY is empty returns baseline untouched
    assert correct_transcript_with_llm(raw) == raw


def test_resolve_default_cpu_threads_respects_cgroup_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify container cgroup vCPU quota is preserved rather than halved to 1 thread on Cloud Run."""
    import backend.services.voice.stt as stt_mod

    monkeypatch.setattr(stt_mod, "_read_cgroup_cpu_limit", lambda: 2)
    assert stt_mod._resolve_default_cpu_threads() == 2

    monkeypatch.setattr(stt_mod, "_read_cgroup_cpu_limit", lambda: 8)
    assert stt_mod._resolve_default_cpu_threads() == 4

    monkeypatch.setattr(stt_mod, "_read_cgroup_cpu_limit", lambda: None)
    monkeypatch.setattr(stt_mod.os, "cpu_count", lambda: 4)
    assert stt_mod._resolve_default_cpu_threads() == 2


def test_is_cached_locally_matches_exact_model_slug_not_substring(tmp_path: Path) -> None:
    """Regression test: cached large-v3-turbo must not falsely mark large-v3 as cached."""
    turbo_dir = tmp_path / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots" / "abc123"
    turbo_dir.mkdir(parents=True)
    (turbo_dir / "model.bin").write_bytes(b"\x00" * 10_000_001)

    adapter_turbo = FasterWhisperAdapter(model_size="large-v3-turbo", download_root=str(tmp_path))
    adapter_v3 = FasterWhisperAdapter(model_size="large-v3", download_root=str(tmp_path))

    assert adapter_turbo._is_cached_locally() is True
    assert adapter_v3._is_cached_locally() is False


def test_voice_status_sanitizes_internal_error_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GET /api/voice/status hides raw exception traces when APP_ENV=prod."""

    class _FailingStub(_StubSTTAdapter):
        def get_status(self) -> dict[str, object]:
            return {
                "status": "error",
                "model_size": "small",
                "compute_type": "int8",
                "is_cached_locally": False,
                "load_time_s": None,
                "detail": "OSError: /secret/internal/path/model.bin missing",
            }

    monkeypatch.setenv("APP_ENV", "prod")
    service = VoiceTranscriptionService(stt_adapter=_FailingStub())
    app.dependency_overrides[get_voice_service] = lambda: service
    try:
        client = TestClient(app)
        resp = client.get("/api/voice/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "error"
        assert "/secret/internal/path" not in body["detail"]
        assert body["detail"] == "Voice model failed to initialize."
    finally:
        app.dependency_overrides.pop(get_voice_service, None)


def test_voice_service_runs_dsp_then_stt_and_bypasses_stt_on_silence() -> None:
    """Verify VoiceTranscriptionService invokes STT on valid speech and short-circuits silence."""
    stub = _StubSTTAdapter()
    service = VoiceTranscriptionService(stt_adapter=stub)

    result = service.transcribe_bytes(_make_speech_wav(), language="vi")
    assert result.text == "So sánh doanh thu AAPL và FPT 10-K FY2024"
    assert result.detected_language == "vi"
    assert result.model_size == "large-v3-turbo-stub"
    assert result.dsp_latency_ms >= 0.0
    assert len(stub.calls) == 1
    assert stub.calls[0]["language"] == "vi"
    assert "AAPL" in str(stub.calls[0]["initial_prompt"])

    # Pure silence must raise EmptySpeechError without invoking Whisper
    with pytest.raises(EmptySpeechError):
        service.transcribe_bytes(_make_speech_wav(silent=True), language="auto")
    assert len(stub.calls) == 1


def test_voice_status_endpoint_reports_model_readiness() -> None:
    """Verify GET /api/voice/status returns structured model readiness metadata."""
    stub = _StubSTTAdapter()
    service = VoiceTranscriptionService(stt_adapter=stub)
    app.dependency_overrides[get_voice_service] = lambda: service

    try:
        client = TestClient(app)
        resp = client.get("/api/voice/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["model_size"] == "large-v3-turbo-stub"
        assert body["is_cached_locally"] is True
    finally:
        app.dependency_overrides.pop(get_voice_service, None)


def test_voice_transcribe_endpoint_happy_path_and_guardrails() -> None:
    """Verify POST /api/voice/transcribe handles valid WAV, silence, bad MIME, and corrupt audio."""
    stub = _StubSTTAdapter(text="Doanh thu n v d a và f p t 10 q", lang="vi")
    service = VoiceTranscriptionService(stt_adapter=stub)
    app.dependency_overrides[get_voice_service] = lambda: service

    try:
        client = TestClient(app)

        # 1. Valid WAV upload
        resp = client.post(
            "/api/voice/transcribe",
            files={"audio": ("sample.wav", _make_speech_wav(), "audio/wav")},
            data={"language": "auto"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["text"] == "Doanh thu NVDA và FPT 10-Q"
        assert body["detected_language"] == "vi"
        assert body["speech_duration_s"] > 0.2
        assert "snr_before_db" in body and "snr_after_db" in body

        # 2. Pure silence -> HTTP 422
        silent_resp = client.post(
            "/api/voice/transcribe",
            files={"audio": ("silent.wav", _make_speech_wav(silent=True), "audio/wav")},
            data={"language": "vi"},
        )
        assert silent_resp.status_code == 422

        # 3. Unsupported MIME -> HTTP 400
        bad_mime = client.post(
            "/api/voice/transcribe",
            files={"audio": ("notes.txt", b"hello world", "text/plain")},
            data={"language": "en"},
        )
        assert bad_mime.status_code == 400

        # 4. Corrupted audio bytes -> HTTP 400
        corrupt = client.post(
            "/api/voice/transcribe",
            files={"audio": ("broken.webm", b"not-valid-webm-data", "audio/webm")},
            data={"language": "auto"},
        )
        assert corrupt.status_code == 400
    finally:
        app.dependency_overrides.pop(get_voice_service, None)


def test_voice_transcribe_endpoint_rejects_oversized_upload_and_enforces_rate_limit() -> None:
    """Verify >10 MB uploads return 413 and burst >5 returns 429 Too Many Requests."""
    stub = _StubSTTAdapter(text="Apple revenue", lang="en")
    service = VoiceTranscriptionService(stt_adapter=stub)
    app.dependency_overrides[get_voice_service] = lambda: service

    try:
        client = TestClient(app)
        oversized = b"\x00" * (10 * 1024 * 1024 + 64)
        resp_413 = client.post(
            "/api/voice/transcribe",
            files={"audio": ("huge.wav", oversized, "audio/wav")},
            data={"language": "en"},
        )
        assert resp_413.status_code == 413

        reset_rate_limiters()
        headers = {"CF-Connecting-IP": "198.51.100.77"}
        wav_bytes = _make_speech_wav()
        for _ in range(5):
            ok = client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.wav", wav_bytes, "audio/wav")},
                data={"language": "en"},
                headers=headers,
            )
            assert ok.status_code == 200

        blocked = client.post(
            "/api/voice/transcribe",
            files={"audio": ("clip.wav", wav_bytes, "audio/wav")},
            data={"language": "en"},
            headers=headers,
        )
        assert blocked.status_code == 429
        assert blocked.json()["error"] == "TooManyRequests"
    finally:
        app.dependency_overrides.pop(get_voice_service, None)
