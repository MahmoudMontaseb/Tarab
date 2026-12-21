/**
 * Upload & Drag-and-Drop Controller (§7.1, §7.3, §7.4, §11.1):
 * - Instant client validation: extension/MIME, <= 15 MB, duration >= 5 s via HTMLAudioElement
 * - Full-window drag overlay + stage drag-over highlight
 * - Upload progress announcements at 25/50/75/100%, elapsed analyzing timer
 * - Magnetic hover on Upload CTA only (max 3px, disabled on hover:none & reduced motion)
 */

import { ApiError, ERROR_COPY, uploadClipForAnalysis } from "./api.js";

const MAX_BYTES = 15 * 1024 * 1024;
const ALLOWED_EXTS = new Set(["mp3", "wav", "flac", "ogg"]);
const ALLOWED_MIMES = new Set([
  "audio/mpeg",
  "audio/mp3",
  "audio/wav",
  "audio/x-wav",
  "audio/wave",
  "audio/flac",
  "audio/x-flac",
  "audio/ogg",
  "application/ogg",
]);

function probeClientAudioDuration(file) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const audio = document.createElement("audio");
    audio.preload = "metadata";

    const cleanup = (dur) => {
      audio.removeAttribute("src");
      audio.load();
      URL.revokeObjectURL(url);
      resolve(dur);
    };

    const timer = window.setTimeout(() => cleanup(null), 2500);
    audio.addEventListener("loadedmetadata", () => {
      window.clearTimeout(timer);
      const d = Number.isFinite(audio.duration) ? audio.duration : null;
      cleanup(d);
    });
    audio.addEventListener("error", () => {
      window.clearTimeout(timer);
      cleanup(null);
    });
    audio.src = url;
  });
}

export function createUploadController({
  getMode,
  getK,
  onUploadStart,
  onUploadProgress,
  onAnalyzingStart,
  onAnalyzeSuccess,
  onAnalyzeError,
  onDragStateChange,
  onAnnounce,
}) {
  const els = {
    uploadCta: document.getElementById("upload-cta"),
    uploadCtaLabel: document.getElementById("upload-cta-label"),
    fileInput: document.getElementById("file-input"),
    stage: document.getElementById("dna-stage"),
    dragOverlay: document.getElementById("drag-overlay"),
    uploadLineFill: document.getElementById("upload-line-fill"),
    uploadStatusText: document.getElementById("upload-status-text"),
    analyzingStatusText: document.getElementById("analyzing-status-text"),
  };

  let inFlightUpload = null;
  let lastFile = null;
  let analyzeTimerId = null;
  let analyzeStartedMs = 0;
  let announcedMilestones = new Set();
  let dragDepth = 0;

  function stopAnalyzeTimer() {
    if (analyzeTimerId !== null) {
      window.clearInterval(analyzeTimerId);
      analyzeTimerId = null;
    }
  }

  function startAnalyzeTimer() {
    stopAnalyzeTimer();
    analyzeStartedMs = performance.now();
    els.analyzingStatusText.textContent = "Analyzing Song DNA… 0.0 s";
    analyzeTimerId = window.setInterval(() => {
      const elapsed = ((performance.now() - analyzeStartedMs) / 1000).toFixed(1);
      els.analyzingStatusText.textContent = `Analyzing Song DNA… ${elapsed} s`;
    }, 100);
  }

  function resetButton() {
    els.uploadCta.disabled = false;
    els.uploadCta.removeAttribute("aria-busy");
    els.uploadCtaLabel.textContent = "Upload 30s clip";
  }

  async function validateFile(file) {
    const ext = (file.name || "").toLowerCase().split(".").pop();
    const mime = (file.type || "").toLowerCase();
    const extOk = ext && ALLOWED_EXTS.has(ext);
    const mimeOk = !mime || ALLOWED_MIMES.has(mime);

    if (!extOk || (!mimeOk && !extOk)) {
      throw new ApiError("unsupported_type", ERROR_COPY.unsupported_type, { retryable: false });
    }
    if (file.size > MAX_BYTES) {
      throw new ApiError("file_too_large", ERROR_COPY.file_too_large, { retryable: false });
    }
    if (file.size === 0) {
      throw new ApiError("decode_failed", ERROR_COPY.decode_failed, { retryable: false });
    }

    const dur = await probeClientAudioDuration(file);
    if (dur !== null && dur < 5.0) {
      throw new ApiError(
        "audio_too_short",
        `This clip is ${dur.toFixed(1)} s long. Song DNA needs at least 5 seconds.`,
        { retryable: false, detail: { analyzed_duration_s: dur } }
      );
    }
  }

  async function handleFile(file) {
    if (!file) return;
    lastFile = file;

    try {
      await validateFile(file);
    } catch (err) {
      if (typeof onAnalyzeError === "function") onAnalyzeError(err);
      return;
    }

    if (inFlightUpload) {
      inFlightUpload.abort();
      inFlightUpload = null;
    }

    announcedMilestones = new Set();
    els.uploadCta.disabled = true;
    els.uploadCta.setAttribute("aria-busy", "true");
    els.uploadCtaLabel.textContent = "Uploading 0%";
    els.uploadLineFill.style.setProperty("--upload-pct", "0%");
    els.uploadStatusText.textContent = `Uploading ${file.name} · 0%`;

    if (typeof onUploadStart === "function") onUploadStart(file);

    const currentMode = getMode();
    const requestedMode =
      currentMode === "v3_mert" || currentMode === "cold_start" ? currentMode : "audio";
    const req = uploadClipForAnalysis(file, {
      mode: requestedMode,
      k: getK(),
      onProgress(pct) {
        els.uploadCtaLabel.textContent = `Uploading ${pct}%`;
        els.uploadLineFill.style.setProperty("--upload-pct", `${pct}%`);
        els.uploadStatusText.textContent = `Uploading ${file.name} · ${pct}%`;
        if (typeof onUploadProgress === "function") onUploadProgress(pct);

        for (const m of [25, 50, 75, 100]) {
          if (pct >= m && !announcedMilestones.has(m)) {
            announcedMilestones.add(m);
            if (typeof onAnnounce === "function") onAnnounce(`Uploading ${m}%`);
          }
        }
      },
      onUploadComplete() {
        els.uploadCtaLabel.textContent = "Analyzing…";
        startAnalyzeTimer();
        if (typeof onAnalyzingStart === "function") onAnalyzingStart();
        if (typeof onAnnounce === "function") onAnnounce("Analyzing Song DNA");
      },
    });

    inFlightUpload = req;
    try {
      const payload = await req.promise;
      stopAnalyzeTimer();
      inFlightUpload = null;
      resetButton();
      if (typeof onAnalyzeSuccess === "function") {
        onAnalyzeSuccess(payload, file);
      }
    } catch (err) {
      stopAnalyzeTimer();
      inFlightUpload = null;
      resetButton();
      if (err && err.code === "aborted") {
        return;
      }
      if (typeof onAnalyzeError === "function") {
        onAnalyzeError(err);
      }
    }
  }

  function openPicker() {
    if (els.uploadCta.disabled) return;
    els.fileInput.value = "";
    els.fileInput.click();
  }

  function retryLastFile() {
    if (lastFile) {
      handleFile(lastFile);
    } else {
      openPicker();
    }
  }

  function cancelIfInFlight() {
    if (!inFlightUpload) return false;
    if (window.confirm("Cancel the current clip upload and analysis?")) {
      inFlightUpload.abort();
      inFlightUpload = null;
      stopAnalyzeTimer();
      resetButton();
      return true;
    }
    return false;
  }

  els.uploadCta.addEventListener("click", openPicker);
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) handleFile(file);
  });

  // Drag & Drop across window and stage (§7.1, §7.3)
  function isFileDrag(ev) {
    return ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes("Files");
  }

  function clearDragUi() {
    dragDepth = 0;
    els.stage.classList.remove("drag-over");
    els.dragOverlay.hidden = true;
    if (typeof onDragStateChange === "function") onDragStateChange(false);
  }

  window.addEventListener("dragenter", (ev) => {
    if (!isFileDrag(ev)) return;
    ev.preventDefault();
    dragDepth += 1;
    const overStage = els.stage.contains(ev.target);
    els.stage.classList.add("drag-over");
    els.dragOverlay.hidden = overStage;
    if (typeof onDragStateChange === "function") onDragStateChange(true);
  });

  window.addEventListener("dragover", (ev) => {
    if (!isFileDrag(ev)) return;
    ev.preventDefault();
    const overStage = els.stage.contains(ev.target);
    els.dragOverlay.hidden = overStage;
  });

  window.addEventListener("dragleave", (ev) => {
    if (!isFileDrag(ev)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      clearDragUi();
    }
  });

  window.addEventListener("drop", (ev) => {
    if (!isFileDrag(ev)) return;
    ev.preventDefault();
    clearDragUi();
    const file = ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // Magnetic hover on Upload CTA only (§11.1: max 3px, hover:hover & no reduced motion)
  const canMagnetic =
    window.matchMedia("(hover: hover)").matches &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (canMagnetic) {
    els.uploadCta.addEventListener("pointermove", (ev) => {
      if (els.uploadCta.disabled) return;
      const rect = els.uploadCta.getBoundingClientRect();
      const dx = ((ev.clientX - (rect.left + rect.width / 2)) / (rect.width / 2)) * 3;
      const dy = ((ev.clientY - (rect.top + rect.height / 2)) / (rect.height / 2)) * 3;
      els.uploadCta.style.setProperty("--cta-mx", `${dx.toFixed(2)}px`);
      els.uploadCta.style.setProperty("--cta-my", `${dy.toFixed(2)}px`);
    });
    els.uploadCta.addEventListener("pointerleave", () => {
      els.uploadCta.style.setProperty("--cta-mx", "0px");
      els.uploadCta.style.setProperty("--cta-my", "0px");
    });
  }

  return {
    openPicker,
    retryLastFile,
    cancelIfInFlight,
    isUploading: () => Boolean(inFlightUpload),
    getLastFile: () => lastFile,
  };
}
