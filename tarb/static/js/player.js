/**
 * Audio Player & Web Audio Analyser:
 * - Single active audio element (dual playback: source clip + matched neighbors)
 * - Lazy AudioContext + AnalyserNode(fftSize=2048, smoothingTimeConstant=0.8)
 * - Exposes live normalized RMS + 4 FFT frequency bands (bass/lowMid/highMid/treble)
 * - Drives the live Crimson brand micro-equalizer beside طَرب
 */

import { paintDnaChip, syncMarqueeViewport } from "./genres.js";

const VOL_STORAGE_KEY = "tarb_player_volume";

export function createPlayer({
  onTimeUpdate,
  onDurationChange,
  onPlayStateChange,
  onPrev,
  onNext,
}) {
  const els = {
    dock: document.getElementById("player-bar"),
    audio: document.getElementById("audio-el"),
    chip: document.getElementById("player-chip"),
    titleViewport: document.getElementById("player-title-viewport"),
    title: document.getElementById("player-title"),
    roleTag: document.getElementById("player-role-tag"),
    artistViewport: document.getElementById("player-artist-viewport"),
    artist: document.getElementById("player-artist"),
    brandEq: document.getElementById("brand-eq"),
    prevBtn: document.getElementById("prev-btn"),
    playBtn: document.getElementById("play-btn"),
    playIcon: document.getElementById("play-btn-icon"),
    nextBtn: document.getElementById("next-btn"),
    muteBtn: document.getElementById("mute-btn"),
    muteIcon: document.getElementById("mute-btn-icon"),
    volSlider: document.getElementById("volume-slider"),
    loopBtn: document.getElementById("loop-btn"),
  };

  let audioCtx = null;
  let analyser = null;
  let timeDomainBuf = null;
  let freqBuf = null;
  let hasTrack = false;
  let currentSrc = "";
  let isEnded = false;
  let volume = 0.85;
  let isMuted = false;
  let isVolDragging = false;

  const rmsPeakHistory = [];
  let smoothedRms = 0;
  let lastRmsSampleMs = performance.now();

  try {
    const saved = window.localStorage.getItem(VOL_STORAGE_KEY);
    if (saved !== null) {
      const parsed = Number(saved);
      if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 1) {
        volume = parsed;
      }
    }
  } catch {
    // ignore storage restriction
  }

  function applyVolume() {
    const effective = isMuted ? 0 : volume;
    els.audio.volume = effective;
    els.audio.muted = isMuted;
    const pct = Math.round(effective * 100);
    els.volSlider.style.setProperty("--vol-pct", `${pct}%`);
    els.volSlider.setAttribute("aria-valuenow", String(pct));
    els.volSlider.setAttribute("aria-valuetext", `${pct}%`);
    els.muteBtn.setAttribute("aria-pressed", isMuted ? "true" : "false");
    els.muteBtn.setAttribute("aria-label", isMuted ? "Unmute" : "Mute");
    const useEl = els.muteIcon.querySelector("use");
    if (useEl) {
      useEl.setAttribute("href", isMuted || effective === 0 ? "/icons.svg#icon-volume-mute" : "/icons.svg#icon-volume");
    }
  }
  applyVolume();

  function ensureWebAudio() {
    if (audioCtx) {
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      return;
    }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    try {
      audioCtx = new Ctx();
      const source = audioCtx.createMediaElementSource(els.audio);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.8;
      source.connect(analyser);
      analyser.connect(audioCtx.destination);
      timeDomainBuf = new Float32Array(analyser.fftSize);
      freqBuf = new Uint8Array(analyser.frequencyBinCount);
    } catch {
      audioCtx = null;
      analyser = null;
    }
  }

  function sampleNormalizedRms() {
    if (!analyser || !timeDomainBuf || els.audio.paused || els.audio.ended) {
      smoothedRms *= 0.9;
      return smoothedRms;
    }
    analyser.getFloatTimeDomainData(timeDomainBuf);
    let sumSq = 0;
    for (let i = 0; i < timeDomainBuf.length; i += 1) {
      const s = timeDomainBuf[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / timeDomainBuf.length);
    const now = performance.now();
    rmsPeakHistory.push({ t: now, rms });
    while (rmsPeakHistory.length > 0 && now - rmsPeakHistory[0].t > 3000) {
      rmsPeakHistory.shift();
    }
    let peak = 0.05;
    for (const item of rmsPeakHistory) {
      if (item.rms > peak) peak = item.rms;
    }
    const rawNorm = Math.max(0, Math.min(1, rms / peak));
    const dt = Math.max(0.001, (now - lastRmsSampleMs) / 1000);
    lastRmsSampleMs = now;
    const alpha = 1 - Math.exp(-dt / 0.12);
    smoothedRms += (rawNorm - smoothedRms) * alpha;
    return smoothedRms;
  }

  function sampleSpectrumBands() {
    const rms = sampleNormalizedRms();
    if (!analyser || !freqBuf || els.audio.paused || els.audio.ended) {
      return { rms, bass: rms * 0.4, lowMid: rms * 0.4, highMid: rms * 0.3, treble: rms * 0.2 };
    }
    analyser.getByteFrequencyData(freqBuf);
    const avgRange = (start, end) => {
      const hi = Math.min(freqBuf.length, end);
      if (hi <= start) return 0;
      let sum = 0;
      for (let i = start; i < hi; i += 1) sum += freqBuf[i];
      return sum / ((hi - start) * 255);
    };
    return {
      rms,
      bass: avgRange(1, 14),
      lowMid: avgRange(14, 52),
      highMid: avgRange(52, 160),
      treble: avgRange(160, 420),
    };
  }

  function setBrandEqBands(bands) {
    if (!els.brandEq) return;
    if (!bands || els.audio.paused || els.audio.ended) {
      els.brandEq.style.setProperty("--eq-boost", "0");
      return;
    }
    const boost = Math.min(1, Math.max(0, (bands.rms || 0) * 1.15));
    els.brandEq.style.setProperty("--eq-boost", boost.toFixed(3));
  }

  function updatePlayButtonVisual(state) {
    const useEl = els.playIcon.querySelector("use");
    const isPlayingNow = state === "playing";
    if (els.dock) {
      els.dock.classList.toggle("is-playing", isPlayingNow);
    }
    if (els.brandEq) {
      els.brandEq.classList.toggle("is-live", isPlayingNow);
      if (!isPlayingNow) setBrandEqBands(null);
    }
    if (state === "playing") {
      if (useEl) useEl.setAttribute("href", "/icons.svg#icon-pause");
      els.playBtn.setAttribute("aria-label", "Pause");
    } else if (state === "ended") {
      if (useEl) useEl.setAttribute("href", "/icons.svg#icon-replay");
      els.playBtn.setAttribute("aria-label", "Replay");
    } else {
      if (useEl) useEl.setAttribute("href", "/icons.svg#icon-play");
      els.playBtn.setAttribute("aria-label", "Play");
    }
  }

  function loadTrack({
    src,
    title,
    artist,
    roleLabel,
    cacheKey,
    genreBlend,
    fallbackGenre,
    autoplay = false,
    startAt = 0,
  }) {
    hasTrack = Boolean(src);

    if (!hasTrack) {
      isEnded = false;
      currentSrc = "";
      els.audio.pause();
      els.audio.removeAttribute("src");
      els.audio.load();
      els.playBtn.disabled = true;
      els.title.textContent = "No clip loaded";
      els.artist.textContent = "";
      els.roleTag.textContent = "Ready";
      paintDnaChip(els.chip, "idle", [], null);
      updatePlayButtonVisual("paused");
      return;
    }

    els.title.textContent = title || "Untitled clip";
    els.title.title = title || "Untitled clip";
    els.artist.textContent = artist ? `· ${artist}` : "";
    els.roleTag.textContent = roleLabel || "Active track";
    paintDnaChip(els.chip, cacheKey, genreBlend, fallbackGenre);
    els.playBtn.disabled = false;
    window.requestAnimationFrame(() => {
      syncMarqueeViewport(els.titleViewport);
      syncMarqueeViewport(els.artistViewport);
    });

    // Seamless continuation: never interrupt or reload if this exact audio URL is already active.
    if (currentSrc === src) {
      if (autoplay && (els.audio.paused || isEnded)) {
        play();
      }
      return;
    }

    isEnded = false;
    currentSrc = src;
    els.audio.pause();
    els.audio.src = src;
    els.audio.load();

    if (startAt > 0) {
      const seekOnce = () => {
        try {
          els.audio.currentTime = Math.min(startAt, els.audio.duration || startAt);
        } catch {
          // ignore
        }
        els.audio.removeEventListener("loadedmetadata", seekOnce);
      };
      els.audio.addEventListener("loadedmetadata", seekOnce);
    }

    updatePlayButtonVisual("paused");
    if (autoplay) {
      play();
    }
  }

  function play() {
    if (!hasTrack) return;
    ensureWebAudio();
    if (isEnded) {
      els.audio.currentTime = 0;
      isEnded = false;
    }
    els.audio.play().catch(() => {
      updatePlayButtonVisual("paused");
    });
  }

  function pause() {
    els.audio.pause();
  }

  function togglePlay() {
    if (!hasTrack) return;
    if (els.audio.paused || isEnded) play();
    else pause();
  }

  function seekTo(seconds) {
    if (!hasTrack || !Number.isFinite(seconds)) return;
    const dur = Number.isFinite(els.audio.duration) ? els.audio.duration : seconds;
    const clamped = Math.max(0, Math.min(dur, seconds));
    try {
      els.audio.currentTime = clamped;
    } catch {
      // ignore
    }
    if (isEnded && clamped < dur) {
      isEnded = false;
      updatePlayButtonVisual(els.audio.paused ? "paused" : "playing");
    }
  }

  function seekBy(deltaS) {
    seekTo((els.audio.currentTime || 0) + deltaS);
  }

  function setNavEnabled({ canPrev, canNext }) {
    els.prevBtn.disabled = !canPrev;
    els.nextBtn.disabled = !canNext;
  }

  function setDisabled(disabled) {
    els.playBtn.disabled = disabled || !hasTrack;
  }

  els.audio.addEventListener("play", () => {
    isEnded = false;
    updatePlayButtonVisual("playing");
    if (typeof onPlayStateChange === "function") onPlayStateChange("playing");
  });

  els.audio.addEventListener("pause", () => {
    if (!els.audio.ended) {
      updatePlayButtonVisual("paused");
      if (typeof onPlayStateChange === "function") onPlayStateChange("paused");
    }
  });

  els.audio.addEventListener("ended", () => {
    isEnded = true;
    updatePlayButtonVisual("ended");
    if (typeof onPlayStateChange === "function") onPlayStateChange("ended");
  });

  els.audio.addEventListener("loadedmetadata", () => {
    if (typeof onDurationChange === "function" && Number.isFinite(els.audio.duration)) {
      onDurationChange(els.audio.duration);
    }
  });

  els.audio.addEventListener("timeupdate", () => {
    if (typeof onTimeUpdate === "function") {
      onTimeUpdate(els.audio.currentTime || 0, els.audio.duration || 0);
    }
  });

  els.playBtn.addEventListener("click", togglePlay);
  els.prevBtn.addEventListener("click", () => {
    if (typeof onPrev === "function") onPrev();
  });
  els.nextBtn.addEventListener("click", () => {
    if (typeof onNext === "function") onNext();
  });

  els.muteBtn.addEventListener("click", () => {
    isMuted = !isMuted;
    applyVolume();
  });

  els.loopBtn.addEventListener("click", () => {
    els.audio.loop = !els.audio.loop;
    els.loopBtn.setAttribute("aria-pressed", els.audio.loop ? "true" : "false");
  });

  function setVolumeFromClientX(clientX) {
    const rect = els.volSlider.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    volume = ratio;
    isMuted = ratio === 0;
    try {
      window.localStorage.setItem(VOL_STORAGE_KEY, String(volume));
    } catch {
      // ignore
    }
    applyVolume();
  }

  els.volSlider.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    isVolDragging = true;
    els.volSlider.setPointerCapture(ev.pointerId);
    setVolumeFromClientX(ev.clientX);
  });

  els.volSlider.addEventListener("pointermove", (ev) => {
    if (isVolDragging) setVolumeFromClientX(ev.clientX);
  });

  els.volSlider.addEventListener("pointerup", (ev) => {
    if (!isVolDragging) return;
    isVolDragging = false;
    try {
      els.volSlider.releasePointerCapture(ev.pointerId);
    } catch {
      // ignore
    }
  });

  els.volSlider.addEventListener("keydown", (ev) => {
    let delta = null;
    if (ev.key === "ArrowLeft" || ev.key === "ArrowDown") delta = -0.05;
    else if (ev.key === "ArrowRight" || ev.key === "ArrowUp") delta = 0.05;
    else if (ev.key === "Home") volume = 0;
    else if (ev.key === "End") volume = 1;
    else return;

    ev.preventDefault();
    if (delta !== null) {
      volume = Math.max(0, Math.min(1, volume + delta));
    }
    isMuted = volume === 0;
    try {
      window.localStorage.setItem(VOL_STORAGE_KEY, String(volume));
    } catch {
      // ignore
    }
    applyVolume();
  });

  // Render initial geometric waveform chip
  paintDnaChip(els.chip, "idle", [], null);

  return {
    loadTrack,
    play,
    pause,
    togglePlay,
    seekTo,
    seekBy,
    setNavEnabled,
    setDisabled,
    sampleNormalizedRms,
    sampleSpectrumBands,
    setBrandEqBands,
    getCurrentTime: () => els.audio.currentTime || 0,
    getDuration: () => (Number.isFinite(els.audio.duration) ? els.audio.duration : 30),
    isPlaying: () => hasTrack && !els.audio.paused && !els.audio.ended,
    hasTrack: () => hasTrack,
  };
}
