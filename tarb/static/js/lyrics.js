/**
 * Frosted Tinted-Glass LIVE SYNCED LYRICS Deck (placed beneath the Song DNA Wave):
 * - Auto-transcribes sung vocals offline via 3-pass faster-whisper with word-level timestamps
 * - Translates real sung vocals line-by-line (EN <-> AR) on GPU via Qwen2.5-3B preserving sync
 * - Auto-falls back to SongDNA-conditioned generation on genuinely instrumental tracks
 * - Permanent 3-layer caching (browser RAM + localStorage + server disk) + live karaoke highlight
 */

import { fetchCachedLyrics, generateTrackLyrics } from "./api.js";

const COPY_SYNTHESIZED_EN = "Synthesized from acoustic features via Qwen2.5-3B";
const COPY_SYNTHESIZED_AR = "كلمات مولّدة محلياً من البصمة الصوتية عبر Qwen2.5-3B";
const COPY_TRANSCRIBED_EN = "Transcribed offline via Whisper";
const COPY_TRANSCRIBED_AR = "تفريغ صوتي متزامن محلياً عبر Whisper";
const COPY_TRANSLATED_EN = "Synced English translation of sung vocals via Qwen2.5-3B";
const COPY_TRANSLATED_AR = "ترجمة عربية متزامنة لكلمات الأغنية عبر Qwen2.5-3B";

const CLIENT_CACHE_KEY = "tarb_lyrics_cache_v2";
const CLIENT_CACHE_MAX = 400;

function createPersistentLyricsStore() {
  const mem = new Map();

  try {
    const raw = window.localStorage.getItem(CLIENT_CACHE_KEY);
    if (raw) {
      const entries = JSON.parse(raw);
      if (Array.isArray(entries)) {
        for (const pair of entries) {
          if (Array.isArray(pair) && pair.length === 2 && typeof pair[0] === "string" && pair[1]) {
            mem.set(pair[0], pair[1]);
          }
        }
      }
    }
  } catch {
    // Ignore storage read restrictions
  }

  function flushToStorage() {
    try {
      const entries = Array.from(mem.entries()).slice(-CLIENT_CACHE_MAX);
      window.localStorage.setItem(CLIENT_CACHE_KEY, JSON.stringify(entries));
    } catch {
      // Trim older half if browser storage quota is tight, keeping full in-memory map intact
      try {
        const entries = Array.from(mem.entries()).slice(-Math.floor(CLIENT_CACHE_MAX / 2));
        window.localStorage.setItem(CLIENT_CACHE_KEY, JSON.stringify(entries));
      } catch {
        // Ignore storage quota errors
      }
    }
  }

  return {
    get(key) {
      return mem.get(key) || null;
    },
    set(key, record) {
      if (!key || !record) return;
      mem.delete(key);
      mem.set(key, record);
      flushToStorage();
    },
  };
}

function buildNormalizedLines(record) {
  if (!record) return [];
  if (Array.isArray(record.synced_lines) && record.synced_lines.length > 0) {
    return record.synced_lines
      .filter((ln) => ln && typeof ln.text === "string" && ln.text.trim().length > 0)
      .map((ln) => ({
        start_s: Math.max(0, Number(ln.start_s) || 0),
        end_s: Math.max(Number(ln.start_s) || 0, Number(ln.end_s) || 0),
        text: ln.text.trim(),
        words: Array.isArray(ln.words) ? ln.words : [],
        timed: true,
      }));
  }
  const rawLines = String(record.lyrics_text || "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  return rawLines.map((text) => ({
    start_s: null,
    end_s: null,
    text,
    words: [],
    timed: false,
  }));
}

function createLineButton(lineObj, lang, onSeek) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "lyric-line is-upcoming";
  btn.setAttribute("dir", "auto");
  btn.lang = lang;

  const wordEls = [];
  const rawWords =
    lineObj.words.length > 0
      ? lineObj.words
      : lineObj.text.split(/\s+/).filter(Boolean).map((w) => ({ w, s: null, e: null }));

  rawWords.forEach((wordObj, idx) => {
    const span = document.createElement("span");
    span.className = "lyric-word";
    span.textContent = wordObj.w;
    btn.appendChild(span);
    if (idx < rawWords.length - 1) {
      btn.appendChild(document.createTextNode(" "));
    }
    wordEls.push({
      el: span,
      s: typeof wordObj.s === "number" ? wordObj.s : null,
      e: typeof wordObj.e === "number" ? wordObj.e : null,
    });
  });

  if (typeof onSeek === "function") {
    btn.addEventListener("click", () => {
      if (typeof lineObj.resolvedStart === "number") {
        onSeek(lineObj.resolvedStart);
      }
    });
  }

  return { btn, wordEls, lineObj };
}

export function createLyricsPanel({ onStatus, onSeek }) {
  const els = {
    card: document.getElementById("lyrics-studio"),
    langRadios: document.querySelectorAll('input[name="lyric-lang"]'),
    generateBtn: document.getElementById("generate-lyrics-btn"),
    generateLabel: document.getElementById("generate-lyrics-label"),
    targetName: document.getElementById("lyrics-target-name"),
    disclaimerEn: document.getElementById("lyrics-disclaimer-text"),
    disclaimerAr: document.getElementById("lyrics-disclaimer-ar"),
    syncHint: document.getElementById("lyrics-sync-hint"),
    meta: document.getElementById("lyrics-meta"),
    errorBox: document.getElementById("lyrics-error"),
    errorText: document.getElementById("lyrics-error-text"),
    retryBtn: document.getElementById("lyrics-retry-btn"),
    output: document.getElementById("lyrics-output"),
  };

  let activeTrackId = null;
  let activeSha256 = null;
  let activeTrackTitle = "";
  let isUploadSource = false;
  let isGenerating = false;
  let hasRenderedLyrics = false;
  let pendingAutoRun = false;
  let retryQueueTimer = null;
  let timerId = null;
  let startedAt = 0;

  let renderedLines = [];
  let lastActiveLineIdx = -2;
  let lastPlaybackS = 0;
  let lastDurationS = 30;
  let lastIsPlaying = false;

  const clientCache = createPersistentLyricsStore();
  const hasTarget = () => activeTrackId !== null || Boolean(activeSha256);
  const currentKey = () => (activeSha256 ? `sha:${activeSha256}` : `tid:${activeTrackId}`);
  const cacheSlotKey = (trackKey, lang) => `${trackKey}:${lang}`;

  function getLang() {
    for (const r of els.langRadios) {
      if (r.checked) return r.value;
    }
    return "en";
  }

  function clearQueuedRetry() {
    if (retryQueueTimer !== null) {
      clearTimeout(retryQueueTimer);
      retryQueueTimer = null;
    }
  }

  function syncModeAndDisclaimer(lang, mode) {
    const isTranscribed = mode === "transcribed";
    const isTranslated = mode === "translated";
    if (els.disclaimerEn) {
      els.disclaimerEn.textContent = isTranscribed
        ? COPY_TRANSCRIBED_EN
        : isTranslated
          ? COPY_TRANSLATED_EN
          : COPY_SYNTHESIZED_EN;
      els.disclaimerEn.hidden = lang === "ar";
    }
    if (els.disclaimerAr) {
      els.disclaimerAr.textContent = isTranscribed
        ? COPY_TRANSCRIBED_AR
        : isTranslated
          ? COPY_TRANSLATED_AR
          : COPY_SYNTHESIZED_AR;
      els.disclaimerAr.hidden = lang !== "ar";
    }
  }

  function showError(message, showRetry = true) {
    if (!message) {
      els.errorBox.hidden = true;
      els.errorText.textContent = "";
      return;
    }
    els.errorText.textContent = message;
    els.retryBtn.hidden = !showRetry;
    els.errorBox.hidden = false;
  }

  function updateIdleButtonLabel() {
    if (!isGenerating) {
      els.generateLabel.textContent = hasRenderedLyrics ? "Re-sync" : "Extract";
    }
  }

  function setBusy(busy) {
    isGenerating = busy;
    els.generateBtn.disabled = busy || !hasTarget();
    els.generateBtn.setAttribute("aria-busy", busy ? "true" : "false");

    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
    }
    if (!busy) {
      updateIdleButtonLabel();
      return;
    }
    startedAt = performance.now();
    els.generateLabel.textContent = "Syncing (0s)…";
    timerId = window.setInterval(() => {
      const sec = Math.floor((performance.now() - startedAt) / 1000);
      els.generateLabel.textContent = `Syncing (${sec}s)…`;
    }, 500);
  }

  function resolveLineBounds(durationS) {
    const safeDur = Number.isFinite(durationS) && durationS > 1 ? durationS : 30;
    const count = renderedLines.length;
    renderedLines.forEach((entry, idx) => {
      if (entry.lineObj.timed) {
        entry.lineObj.resolvedStart = entry.lineObj.start_s;
        entry.lineObj.resolvedEnd = Math.max(entry.lineObj.end_s, entry.lineObj.start_s + 0.4);
      } else {
        entry.lineObj.resolvedStart = (idx / count) * safeDur;
        entry.lineObj.resolvedEnd = ((idx + 1) / count) * safeDur;
      }
    });
  }

  function highlightActiveWords(entry, currentTimeS) {
    const words = entry.wordEls;
    if (words.length === 0) return;

    const lineStart = entry.lineObj.resolvedStart || 0;
    const lineEnd = Math.max(lineStart + 0.3, entry.lineObj.resolvedEnd || lineStart + 2);

    for (let i = 0; i < words.length; i += 1) {
      const w = words[i];
      const wStart =
        w.s !== null ? w.s : lineStart + (i / words.length) * (lineEnd - lineStart);
      const wEnd =
        w.e !== null ? w.e : lineStart + ((i + 1) / words.length) * (lineEnd - lineStart);
      const cl = w.el.classList;

      if (currentTimeS >= wEnd) {
        cl.add("is-spoken");
        cl.remove("is-sweeping");
        w.el.style.removeProperty("--word-fill");
      } else if (currentTimeS > wStart) {
        const pct = Math.max(0, Math.min(100, ((currentTimeS - wStart) / Math.max(0.08, wEnd - wStart)) * 100));
        cl.remove("is-spoken");
        cl.add("is-sweeping");
        w.el.style.setProperty("--word-fill", `${pct.toFixed(1)}%`);
      } else {
        cl.remove("is-spoken", "is-sweeping");
        w.el.style.removeProperty("--word-fill");
      }
    }
  }

  function scrollLineIntoView(btn) {
    if (!btn || !els.output) return;
    const targetTop = Math.max(
      0,
      btn.offsetTop - els.output.offsetTop - els.output.clientHeight / 2 + btn.clientHeight / 2
    );
    els.output.scrollTo({ top: targetTop, behavior: "smooth" });
  }

  function findActiveLineIndex(playbackS) {
    let activeIdx = -1;
    for (let i = 0; i < renderedLines.length; i += 1) {
      const { resolvedStart, resolvedEnd } = renderedLines[i].lineObj;
      if (playbackS >= resolvedStart && playbackS <= resolvedEnd + 0.12) {
        return i;
      }
      if (playbackS >= resolvedStart) {
        activeIdx = i;
      }
    }
    return activeIdx === -1 && playbackS > 0.05 ? 0 : activeIdx;
  }

  function applyLineStateClasses(activeIdx) {
    renderedLines.forEach((entry, idx) => {
      const cl = entry.btn.classList;
      const dist = activeIdx >= 0 ? Math.abs(idx - activeIdx) : 1;
      cl.toggle("is-past", activeIdx >= 0 && idx < activeIdx);
      cl.toggle("is-active", idx === activeIdx);
      cl.toggle("is-near", activeIdx >= 0 && dist === 1);
      cl.toggle("is-far", activeIdx >= 0 && dist >= 2);
      cl.toggle("is-upcoming", activeIdx < 0 || idx > activeIdx);
      if (idx !== activeIdx) {
        entry.wordEls.forEach((w) => {
          w.el.classList.remove("is-spoken", "is-sweeping");
          w.el.style.removeProperty("--word-fill");
        });
      }
    });
  }

  function syncPlaybackTime(currentTimeS, durationS, isPlaying) {
    lastPlaybackS = Number(currentTimeS) || 0;
    if (Number.isFinite(durationS) && durationS > 1) {
      lastDurationS = durationS;
    }
    lastIsPlaying = Boolean(isPlaying);

    const hasLines = renderedLines.length > 0;
    if (els.card) {
      els.card.classList.toggle("is-synced-live", lastIsPlaying && hasLines);
    }
    if (!hasLines) return;

    resolveLineBounds(lastDurationS);
    const activeIdx = findActiveLineIndex(lastPlaybackS);

    if (activeIdx !== lastActiveLineIdx) {
      lastActiveLineIdx = activeIdx;
      applyLineStateClasses(activeIdx);
      if (activeIdx >= 0 && (lastIsPlaying || lastPlaybackS > 0)) {
        scrollLineIntoView(renderedLines[activeIdx].btn);
      }
    }
    if (activeIdx >= 0 && (lastIsPlaying || lastPlaybackS > 0)) {
      highlightActiveWords(renderedLines[activeIdx], lastPlaybackS);
    }
  }

  function renderRecord(record, cached, lang) {
    showError("");
    const mode = record ? record.mode || "synthesized" : null;
    hasRenderedLyrics = Boolean(record);
    renderedLines = [];
    lastActiveLineIdx = -2;

    syncModeAndDisclaimer(lang, mode);
    updateIdleButtonLabel();
    els.output.setAttribute("dir", "auto");
    els.output.lang = lang;
    els.output.textContent = "";

    if (!record) {
      const langName = lang === "ar" ? "Arabic" : "English";
      els.meta.textContent = `Scanning ${langName} vocals…`;
      if (els.syncHint) els.syncHint.hidden = true;
      els.output.classList.add("is-placeholder");
      els.output.textContent = `Scanning audio for sung vocals (${langName})…`;
      return;
    }

    const latencyStr =
      typeof record.latency_seconds === "number" ? `${record.latency_seconds.toFixed(1)}s` : "";
    const statusLabel = cached
      ? "Cached"
      : latencyStr
        ? `Completed in ${latencyStr}`
        : "Processed offline";
    const modeLabel =
      mode === "transcribed" ? "Transcribed" : mode === "translated" ? "Translated" : "AI Synthesized";
    els.meta.textContent = `${modeLabel} · ${statusLabel} · ${record.model_id || "local model"}`;
    els.output.classList.remove("is-placeholder");

    const lines = buildNormalizedLines(record);
    if (lines.length === 0) {
      els.output.textContent = record.lyrics_text || "";
      return;
    }

    const frag = document.createDocumentFragment();
    for (const lineObj of lines) {
      const built = createLineButton(lineObj, lang, onSeek);
      renderedLines.push(built);
      frag.appendChild(built.btn);
    }
    els.output.appendChild(frag);
    if (els.syncHint) {
      els.syncHint.hidden = true;
    }
    syncPlaybackTime(lastPlaybackS, lastDurationS, lastIsPlaying);
  }

  let busyRetryCount = 0;
  const MAX_BUSY_RETRIES = 15;

  function handleGenerateFailure(err, expectedKey) {
    if (currentKey() !== expectedKey) return;
    if (err.status === 409 && busyRetryCount < MAX_BUSY_RETRIES) {
      busyRetryCount += 1;
      retryQueueTimer = window.setTimeout(() => {
        if (currentKey() === expectedKey) {
          runGenerate({ regenerate: false, auto: true });
        }
      }, 1200);
      return;
    }
    busyRetryCount = 0;
    let msg = err.message || "Lyric extraction failed.";
    if (err.status === 422) {
      msg = "Generated lyrics failed validation and were withheld.";
    } else if (err.status === 504) {
      msg = "Offline lyric processing timed out.";
    }
    showError(msg, true);
  }

  async function runGenerate({ regenerate = false, auto = false } = {}) {
    if (!hasTarget()) return;
    if (isGenerating) {
      if (auto) pendingAutoRun = true;
      return;
    }

    clearQueuedRetry();
    const expectedKey = currentKey();
    const targetLang = getLang();
    showError("");
    if (auto && !hasRenderedLyrics) {
      els.output.classList.add("is-placeholder");
      els.output.textContent = `Extracting live synced vocals for ${activeTrackTitle || "track"}…`;
    }
    setBusy(true);

    try {
      const payload = await generateTrackLyrics({
        trackId: activeTrackId,
        sha256: activeSha256,
        lang: targetLang,
        regenerate,
      });
      if (payload && payload.record) {
        busyRetryCount = 0;
        clientCache.set(cacheSlotKey(expectedKey, targetLang), payload.record);
      }
      if (currentKey() === expectedKey && getLang() === targetLang) {
        renderRecord(payload.record, Boolean(payload.cached), targetLang);
        if (typeof onStatus === "function") {
          const recMode = payload.record && payload.record.mode;
          const badge =
            recMode === "transcribed"
              ? "Live synced lyrics"
              : recMode === "translated"
                ? "Translated synced lyrics"
                : "AI synthesized lyrics";
          onStatus(`${badge} ready.`);
        }
      }
    } catch (err) {
      handleGenerateFailure(err, expectedKey);
    } finally {
      setBusy(false);
      if (pendingAutoRun && hasTarget()) {
        pendingAutoRun = false;
        inspectCache({ autoTrigger: true });
      }
    }
  }

  async function inspectCache({ autoTrigger = true } = {}) {
    clearQueuedRetry();
    showError("");
    const lang = getLang();
    hasRenderedLyrics = false;
    renderedLines = [];
    syncModeAndDisclaimer(lang, null);
    updateIdleButtonLabel();
    els.output.setAttribute("dir", "auto");
    els.output.lang = lang;

    if (!hasTarget()) {
      els.generateBtn.disabled = true;
      els.output.classList.add("is-placeholder");
      els.output.textContent = "Pick a track or upload a 30s clip to display live synced lyrics.";
      return;
    }

    els.generateBtn.disabled = isGenerating;
    const expectedKey = currentKey();
    const localHit = clientCache.get(cacheSlotKey(expectedKey, lang));
    if (localHit) {
      renderRecord(localHit, true, lang);
      return;
    }

    try {
      const payload = await fetchCachedLyrics({
        trackId: activeTrackId,
        sha256: activeSha256,
        lang,
      });
      if (currentKey() !== expectedKey || getLang() !== lang) return;
      if (payload.cached && payload.record) {
        clientCache.set(cacheSlotKey(expectedKey, lang), payload.record);
        renderRecord(payload.record, true, lang);
        return;
      }
      renderRecord(null, false, lang);
      if (autoTrigger && payload.generator_ready) {
        runGenerate({ regenerate: false, auto: true });
      }
    } catch (err) {
      if (currentKey() !== expectedKey) return;
      showError(err.message || "Unable to inspect offline lyric cache.", true);
    }
  }

  function setTrack({ trackId = null, sha256 = null, title = "", isUpload = false }) {
    const nextId = typeof trackId === "number" && Number.isFinite(trackId) ? trackId : null;
    const nextSha = typeof sha256 === "string" && sha256.length === 64 ? sha256 : null;
    const changed =
      nextId !== activeTrackId ||
      nextSha !== activeSha256 ||
      title !== activeTrackTitle ||
      Boolean(isUpload) !== isUploadSource;

    activeTrackId = nextId;
    activeSha256 = nextSha;
    activeTrackTitle = title || "";
    isUploadSource = Boolean(isUpload);

    if (!changed && hasRenderedLyrics) {
      return;
    }

    if (els.targetName) {
      els.targetName.textContent = activeTrackTitle || "";
      els.targetName.title =
        activeTrackId !== null ? `${activeTrackTitle} (#${activeTrackId})` : activeTrackTitle;
    }

    if (changed && hasTarget()) {
      showError("");
      hasRenderedLyrics = false;
      renderedLines = [];
      lastActiveLineIdx = -2;
      syncModeAndDisclaimer(getLang(), null);
      els.output.classList.add("is-placeholder");
      els.output.textContent = "";
    }
    inspectCache({ autoTrigger: true });
  }

  for (const radio of els.langRadios) {
    radio.addEventListener("change", () => {
      inspectCache({ autoTrigger: true });
    });
  }

  els.generateBtn.addEventListener("click", () => {
    runGenerate({ regenerate: hasRenderedLyrics, auto: false });
  });
  els.retryBtn.addEventListener("click", () => {
    if (hasTarget()) runGenerate({ regenerate: false, auto: false });
    else inspectCache({ autoTrigger: true });
  });

  inspectCache({ autoTrigger: false });

  return {
    setTrack,
    getLang,
    syncPlaybackTime,
  };
}
