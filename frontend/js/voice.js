/**
 * Corporate Filing Intelligence - Browser Voice Recorder & Live Waveform Controller
 * Captures clean microphone audio (headset or built-in laptop mic), renders a live
 * Web Audio API AnalyserNode waveform while recording, switches the Mic button into
 * a compact loading spinner with an adjacent cancel (X) button while transcribing,
 * and populates #query-input for user review prior to submission.
 */

import { transcribeVoiceApi } from "./api.js";

const MAX_RECORDING_SECONDS = 58;

function pickSupportedMimeType() {
  if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

function formatDuration(seconds) {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function createVoiceController({
  micBtn,
  abortBtn,
  barEl,
  canvasEl,
  timerEl,
  cancelBtn,
  badgeEl,
  queryInput,
}) {
  if (!micBtn || !queryInput) {
    return { isRecording: () => false, stopAndCancel: () => {} };
  }

  let mediaRecorder = null;
  let mediaStream = null;
  let audioContext = null;
  let analyser = null;
  let animFrameId = null;
  let timerIntervalId = null;
  let activeAbortController = null;
  let badgeTimeoutId = null;
  let recordedChunks = [];
  let isRecording = false;
  let isProcessing = false;
  let discardOnStop = false;
  let startedAtMs = 0;

  function showBadge(message, isError = false) {
    if (!badgeEl) return;
    if (badgeTimeoutId) {
      clearTimeout(badgeTimeoutId);
      badgeTimeoutId = null;
    }
    badgeEl.textContent = message;
    badgeEl.classList.toggle("error", Boolean(isError));
    badgeEl.style.display = "inline-flex";
    badgeTimeoutId = setTimeout(() => {
      badgeEl.style.display = "none";
    }, isError ? 6000 : 8000);
  }

  function hideBadge() {
    if (!badgeEl) return;
    if (badgeTimeoutId) {
      clearTimeout(badgeTimeoutId);
      badgeTimeoutId = null;
    }
    badgeEl.style.display = "none";
  }

  function setRecordingBarVisible(visible) {
    if (!barEl) return;
    barEl.style.display = visible ? "flex" : "none";
    barEl.classList.toggle("recording", Boolean(visible));
  }

  function updateMicButtonUI() {
    micBtn.classList.toggle("recording", isRecording);
    micBtn.classList.toggle("processing", isProcessing);
    micBtn.disabled = isProcessing;
    if (abortBtn) {
      abortBtn.style.display = isProcessing ? "inline-flex" : "none";
    }
    if (isRecording) {
      micBtn.title = "Dừng ghi âm và chuyển thành văn bản";
      micBtn.setAttribute("aria-label", "Dừng ghi âm");
    } else if (isProcessing) {
      micBtn.title = "Đang xử lý giọng nói...";
      micBtn.setAttribute("aria-label", "Đang xử lý giọng nói");
    } else {
      micBtn.title = "Ghi âm câu hỏi bằng giọng nói (Việt / Anh)";
      micBtn.setAttribute("aria-label", "Ghi âm giọng nói");
    }
  }

  function cleanupAudioGraph() {
    if (animFrameId) {
      cancelAnimationFrame(animFrameId);
      animFrameId = null;
    }
    if (timerIntervalId) {
      clearInterval(timerIntervalId);
      timerIntervalId = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        track.stop();
      }
      mediaStream = null;
    }
    if (audioContext) {
      audioContext.close().catch(() => {});
      audioContext = null;
    }
    analyser = null;
  }

  function drawWaveform() {
    if (!canvasEl || !analyser || !isRecording) return;
    const ctx = canvasEl.getContext("2d");
    if (!ctx) return;

    const width = canvasEl.width;
    const height = canvasEl.height;
    const freqData = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(freqData);

    ctx.clearRect(0, 0, width, height);
    const barCount = 24;
    const step = Math.max(1, Math.floor(freqData.length / barCount));
    const barWidth = Math.max(2, Math.floor((width - (barCount - 1) * 3) / barCount));
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    ctx.fillStyle = isLight ? "#0284c7" : "#38bdf8";

    for (let i = 0; i < barCount; i++) {
      const value = freqData[i * step] || 0;
      const normalized = Math.max(0.12, value / 255);
      const barHeight = Math.max(3, Math.round(normalized * (height - 4)));
      const x = i * (barWidth + 3);
      const y = Math.round((height - barHeight) / 2);
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(x, y, barWidth, barHeight, 2);
      } else {
        ctx.rect(x, y, barWidth, barHeight);
      }
      ctx.fill();
    }

    animFrameId = requestAnimationFrame(drawWaveform);
  }

  function insertTranscriptIntoInput(text) {
    const clean = (text || "").trim();
    if (!clean) return;
    const existing = queryInput.value.trim();
    queryInput.value = existing ? `${existing} ${clean}` : clean;
    queryInput.dispatchEvent(new Event("input", { bubbles: true }));
    queryInput.focus();
    const endPos = queryInput.value.length;
    if (queryInput.setSelectionRange) {
      queryInput.setSelectionRange(endPos, endPos);
    }
  }

  async function processRecordedAudio(blob) {
    isProcessing = true;
    activeAbortController = new AbortController();
    setRecordingBarVisible(false);
    updateMicButtonUI();

    try {
      const data = await transcribeVoiceApi(blob, "auto", activeAbortController.signal);
      insertTranscriptIntoInput(data.text);

      const langLabel = (data.detected_language || "vi/en").toUpperCase();
      const totalSec = ((data.total_latency_ms || 0) / 1000).toFixed(1);
      const snrBefore = Number(data.snr_before_db || 0).toFixed(1);
      const snrAfter = Number(data.snr_after_db || 0).toFixed(1);
      showBadge(`${langLabel} · ${totalSec}s · SNR ${snrBefore} → ${snrAfter} dB`, false);
    } catch (err) {
      if (err && err.name === "AbortError") {
        hideBadge();
      } else {
        const msg = err && err.message ? err.message : "Không thể xử lý bản ghi âm.";
        showBadge(msg, true);
      }
    } finally {
      activeAbortController = null;
      isProcessing = false;
      updateMicButtonUI();
    }
  }

  async function startRecording() {
    if (isRecording || isProcessing) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showBadge("Trình duyệt chưa hỗ trợ ghi âm micro (cần HTTPS hoặc localhost).", true);
      return;
    }

    hideBadge();
    try {
      // Keep WebRTC AEC + AGC for mic hardware leveling; disable browser NS to preserve final consonants
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
    } catch (err) {
      const name = err && err.name ? err.name : "";
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        showBadge("Trình duyệt đang chặn quyền Micro. Hãy cho phép quyền Micro rồi thử lại.", true);
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        showBadge("Không tìm thấy thiết bị Micro (tai nghe hoặc mic máy tính).", true);
      } else {
        showBadge("Không thể khởi tạo Micro. Vui lòng kiểm tra thiết bị âm thanh.", true);
      }
      return;
    }

    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        audioContext = new AudioCtx();
        const source = audioContext.createMediaStreamSource(mediaStream);
        analyser = audioContext.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.72;
        source.connect(analyser);
      }

      const mimeType = pickSupportedMimeType();
      recordedChunks = [];
      discardOnStop = false;
      mediaRecorder = mimeType
        ? new MediaRecorder(mediaStream, { mimeType })
        : new MediaRecorder(mediaStream);

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          recordedChunks.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const shouldDiscard = discardOnStop;
        const chunks = recordedChunks;
        const resolvedMime = (mediaRecorder && mediaRecorder.mimeType) || mimeType || "audio/webm";
        recordedChunks = [];
        mediaRecorder = null;
        cleanupAudioGraph();

        if (shouldDiscard || chunks.length === 0) {
          setRecordingBarVisible(false);
          return;
        }
        const blob = new Blob(chunks, { type: resolvedMime });
        if (blob.size < 200) {
          setRecordingBarVisible(false);
          showBadge("Bản ghi âm quá ngắn. Hãy nói rõ hơn rồi bấm dừng.", true);
          return;
        }
        processRecordedAudio(blob);
      };

      mediaRecorder.start(200);
      isRecording = true;
      startedAtMs = Date.now();
      updateMicButtonUI();
      setRecordingBarVisible(true);
      if (timerEl) timerEl.textContent = "00:00";

      timerIntervalId = setInterval(() => {
        const elapsedSec = (Date.now() - startedAtMs) / 1000;
        if (timerEl) timerEl.textContent = formatDuration(elapsedSec);
        if (elapsedSec >= MAX_RECORDING_SECONDS) {
          stopRecording(false);
        }
      }, 250);

      drawWaveform();
    } catch (_err) {
      cleanupAudioGraph();
      isRecording = false;
      updateMicButtonUI();
      setRecordingBarVisible(false);
      showBadge("Không thể bắt đầu ghi âm trên trình duyệt này.", true);
    }
  }

  function stopRecording(discard = false) {
    if (!isRecording) return;
    isRecording = false;
    discardOnStop = Boolean(discard);
    updateMicButtonUI();
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    } else {
      cleanupAudioGraph();
      setRecordingBarVisible(false);
    }
  }

  micBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecording(false);
    } else {
      startRecording();
    }
  });

  if (cancelBtn) {
    cancelBtn.addEventListener("click", () => {
      if (isRecording) {
        stopRecording(true);
      }
    });
  }

  if (abortBtn) {
    abortBtn.addEventListener("click", () => {
      if (isProcessing && activeAbortController) {
        activeAbortController.abort();
      }
    });
  }

  return {
    isRecording: () => isRecording,
    stopAndCancel: () => stopRecording(true),
  };
}
