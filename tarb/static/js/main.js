/**
 * Main Bootstrap, State Store, Bento Top Navigation, Search, History, and Keyboard Shortcuts.
 */

import {
  fetchCatalog,
  queryTrack,
  requeryCachedUpload,
} from "./api.js";
import { createBgWave } from "./bg-wave.js";
import { createDnaCanvas } from "./dna-canvas.js";
import {
  buildGenrePillsData,
  formatBlendAriaLabel,
  formatLicenseShort,
  formatNumberWithCommas,
  formatTime,
  getGenreStyle,
  renderGenrePills,
  syncMarqueeViewport,
} from "./genres.js";
import { createLyricsPanel } from "./lyrics.js";
import { createMatchesRail } from "./matches.js";
import { createPlayer } from "./player.js";
import { createRadarPanel } from "./radar.js";
import { createSeekbar } from "./seekbar.js";
import { createUploadController } from "./upload.js";

const HISTORY_KEY = "tarb_session_history_v1";
const FAVORITES_KEY = "tarb_favorites_v1";
const HISTORY_MAX = 20;

const state = {
  v2ModelReady: false,
  v3ModelReady: false,
  v3UploadReady: false,
  catalogGenres: [],
  catalogTracks: [],
  activeView: "analyze", // analyze | catalog | history | licenses
  activeStageTab: "dna", // dna | radar
  historyTab: "recent", // recent | favorites
  lyricsFocused: false,
  autoplayRadio: true,

  source: null,
  neighbors: [],
  mode: "audio",
  k: 10,
  excludeSameArtist: false,

  previewNeighborIndex: -1,
  pivotStack: [],
  playedTrackIds: new Set(),
  activeBlobUrl: null,
  lastRetryAction: null,
  history: [],
  favorites: [],
};

const els = {
  wordmarkLink: document.getElementById("wordmark-link"),
  navDock: document.getElementById("nav-dock"),
  navDockSlider: document.getElementById("nav-dock-slider"),
  navPills: document.querySelectorAll(".nav-pill"),

  searchForm: document.getElementById("catalog-search-form"),
  searchInput: document.getElementById("catalog-search-input"),
  searchPopover: document.getElementById("search-results-popover"),

  views: {
    analyze: document.getElementById("view-analyze"),
    catalog: document.getElementById("view-catalog"),
    history: document.getElementById("view-history"),
    licenses: document.getElementById("view-licenses"),
  },

  leftBentoStack: document.getElementById("left-bento-stack"),
  lyricsCard: document.getElementById("lyrics-studio"),
  lyricsFocusBtn: document.getElementById("lyrics-focus-btn"),
  lyricsFocusIcon: document.getElementById("lyrics-focus-icon"),
  favBtn: document.getElementById("fav-btn"),
  autoplayBtn: document.getElementById("autoplay-btn"),
  loopBtn: document.getElementById("loop-btn"),
  historyTabs: document.querySelectorAll("[data-history-tab]"),

  stage: document.getElementById("dna-stage"),
  stageTabs: document.querySelectorAll(".stage-tab"),
  stagePanels: {
    dna: document.getElementById("panel-dna"),
    radar: document.getElementById("panel-radar"),
  },
  stageTitleViewport: document.getElementById("stage-title-viewport"),
  stageTitle: document.getElementById("stage-title"),
  stageArtistViewport: document.getElementById("stage-artist-viewport"),
  stageArtist: document.getElementById("stage-artist"),
  stageLongNotice: document.getElementById("stage-long-notice"),
  stageFooter: document.getElementById("stage-footer"),
  genrePills: document.getElementById("genre-pills"),
  readoutTempoVal: document.getElementById("readout-tempo-val"),
  readoutBrightnessVal: document.getElementById("readout-brightness-val"),
  readoutEnergyVal: document.getElementById("readout-energy-val"),
  dnaCanvas: document.getElementById("dna-canvas"),

  overlays: {
    idle: document.getElementById("overlay-idle"),
    drag: document.getElementById("overlay-drag"),
    upload: document.getElementById("overlay-upload"),
    analyzing: document.getElementById("overlay-analyzing"),
    error: document.getElementById("overlay-error"),
  },
  sampleTrackBtn: document.getElementById("sample-track-btn"),
  errorMessageText: document.getElementById("error-message-text"),
  errorChooseBtn: document.getElementById("error-choose-btn"),
  errorRetryBtn: document.getElementById("error-retry-btn"),

  catalogSummary: document.getElementById("catalog-summary"),
  catalogCountBadge: document.getElementById("catalog-count-badge"),
  catalogFilterInput: document.getElementById("catalog-filter-input"),
  catalogGenreChips: document.getElementById("catalog-genre-chips"),
  catalogList: document.getElementById("catalog-list"),
  historyList: document.getElementById("history-list"),
  historyCountBadge: document.getElementById("history-count-badge"),
  historyStatCount: document.getElementById("history-stat-count"),
  historyOpenCatalogBtn: document.getElementById("history-open-catalog-btn"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
  licensesCountBadge: document.getElementById("licenses-count-badge"),
  licensesTbody: document.getElementById("licenses-tbody"),

  shortcutsBtn: document.getElementById("shortcuts-btn"),
  shortcutsDialog: document.getElementById("shortcuts-dialog"),
  shortcutsCloseBtn: document.getElementById("shortcuts-close-btn"),
  srStatus: document.getElementById("sr-status"),
  srAlert: document.getElementById("sr-alert"),
};

function announceStatus(message) {
  els.srStatus.textContent = "";
  window.requestAnimationFrame(() => {
    els.srStatus.textContent = message;
  });
}

function announceAlert(message) {
  els.srAlert.textContent = "";
  window.requestAnimationFrame(() => {
    els.srAlert.textContent = message;
  });
}

// ==========================================================================
// Sub-modules Initialization
// ==========================================================================
const bgWave = createBgWave(document.getElementById("bg-wave-canvas"));
const dnaCanvas = createDnaCanvas(els.dnaCanvas);
const radarPanel = createRadarPanel();
const lyricsPanel = createLyricsPanel({
  onStatus: announceStatus,
  onSeek(timeS) {
    player.seekTo(timeS);
    if (!player.isPlaying()) player.play();
  },
});

let isScrubbing = false;

const seekbar = createSeekbar({
  onSeek(timeS) {
    player.seekTo(timeS);
  },
  onScrubStart() {
    isScrubbing = true;
  },
  onScrubSegment(seg) {
    dnaCanvas.setSegmentBlend(seg, true);
  },
  onScrubEnd() {
    isScrubbing = false;
  },
});

const player = createPlayer({
  onTimeUpdate(timeS) {
    seekbar.updateTime(timeS);
    if (player.isPlaying() && !isScrubbing) {
      dnaCanvas.setAudioBands(player.sampleSpectrumBands());
      const seg = seekbar.findSegmentAt(timeS);
      dnaCanvas.setSegmentBlend(seg, false);
    }
  },
  onDurationChange(durS) {
    seekbar.updateDuration(durS);
  },
  onPlayStateChange(playState) {
    dnaCanvas.setPlaybackState(playState);
    if (els.stage) {
      els.stage.classList.toggle("is-playing", playState === "playing");
    }
    lyricsPanel.syncPlaybackTime(
      player.getCurrentTime(),
      player.getDuration(),
      playState === "playing"
    );
    if (playState === "ended" && state.autoplayRadio) {
      advanceAutoplayRadio();
    }
  },
  onPrev() {
    stepMatch(-1);
  },
  onNext() {
    stepMatch(1);
  },
});

// 60fps Web Audio FFT band feed into the live 3D ribbon mesh, 7-Axis Radar pulse, Live Lyrics sync, and brand EQ stem
function pollAudioReactive() {
  if (player.isPlaying()) {
    const bands = player.sampleSpectrumBands();
    dnaCanvas.setAudioBands(bands);
    player.setBrandEqBands(bands);
    radarPanel.tickLivePulse(player.sampleNormalizedRms());
    lyricsPanel.syncPlaybackTime(player.getCurrentTime(), player.getDuration(), true);
  } else {
    radarPanel.tickLivePulse(0);
  }
  window.requestAnimationFrame(pollAudioReactive);
}
window.requestAnimationFrame(pollAudioReactive);

let marqueeResizeTimer = null;
window.addEventListener("resize", () => {
  if (marqueeResizeTimer) clearTimeout(marqueeResizeTimer);
  marqueeResizeTimer = setTimeout(() => {
    syncMarqueeViewport(els.stageTitleViewport);
    syncMarqueeViewport(els.stageArtistViewport);
    const activePill = document.querySelector(".nav-pill.active");
    if (activePill) moveNavSlider(activePill, true);
  }, 120);
});

const matchesRail = createMatchesRail({
  onSelectNeighbor(index) {
    pivotToMatchedTrack(index);
  },
  onPreviewNeighbor(index) {
    state.previewNeighborIndex = index;
    syncRadarComparison();
  },
  onBackToSource() {
    stepBackPivot();
  },
  onModeChange(newMode) {
    state.mode = newMode;
    requeryCurrentSource();
  },
  onExcludeArtistChange(checked) {
    state.excludeSameArtist = checked;
    requeryCurrentSource();
  },
  onShowMore() {
    state.k = Math.min(50, state.k + 10);
    requeryCurrentSource();
  },
  onClearFilters() {
    state.excludeSameArtist = false;
    requeryCurrentSource();
  },
  onRetry() {
    requeryCurrentSource();
  },
});

function resolveUploadMode() {
  if (state.mode === "v3_mert" && state.v3UploadReady) return "v3_mert";
  if ((state.mode === "cold_start" || state.mode === "v3_mert") && state.v2ModelReady) {
    return "cold_start";
  }
  return "audio";
}

const uploadCtrl = createUploadController({
  getMode: () => resolveUploadMode(),
  getK: () => state.k,
  onUploadStart() {
    switchView("analyze");
    switchStageTab("dna");
    setStageOverlay("upload");
    dnaCanvas.setUploading();
    player.setDisabled(true);
    seekbar.configure({ duration: 0, analyzedDuration: 0, segs: [], enabled: false });
  },
  onAnalyzingStart() {
    setStageOverlay("analyzing");
    dnaCanvas.setScanning();
    matchesRail.showLoading();
  },
  onAnalyzeSuccess(payload, file) {
    applyUploadPayload(payload, file);
  },
  onAnalyzeError(err) {
    showStageError(err, () => uploadCtrl.retryLastFile());
  },
  onDragStateChange(active) {
    if (!state.source && !uploadCtrl.isUploading()) {
      dnaCanvas.setDragOver(active);
      setStageOverlay(active ? "drag" : "idle");
    }
  },
  onAnnounce: announceStatus,
});

// ==========================================================================
// Stage Helpers & Overlays
// ==========================================================================
function setStageOverlay(name) {
  for (const [key, node] of Object.entries(els.overlays)) {
    node.hidden = key !== name;
  }
}

function extractReadouts(radar) {
  const map = new Map((radar || []).map((a) => [a.key, a]));
  const tempo = map.get("tempo");
  const brightness = map.get("brightness");
  const energy = map.get("energy");
  return {
    tempoVal: tempo ? tempo.raw_value : 120,
    brightnessVal: brightness ? brightness.raw_value : 2000,
    tempoText: tempo ? `${Math.round(tempo.raw_value)} BPM` : "—",
    brightnessText: brightness ? `${formatNumberWithCommas(brightness.raw_value)} Hz` : "—",
    energyText: energy ? `${Number(energy.raw_value).toFixed(3)} RMS` : "—",
  };
}

function animatePillCountUp(containerEl) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const pctEls = containerEl.querySelectorAll(".genre-pill-pct");
  pctEls.forEach((el) => {
    const target = Number(el.dataset.targetPct) || 0;
    const obj = { val: 0 };
    dnaCanvas.tween(obj, {
      val: target,
      duration: 0.55,
      ease: "power2.out",
      onUpdate() {
        el.textContent = `${Math.round(obj.val)}%`;
      },
    });
  });
}

function syncRadarComparison({ forceBloom = false } = {}) {
  const previewNbr =
    state.previewNeighborIndex >= 0 && state.previewNeighborIndex < state.neighbors.length
      ? state.neighbors[state.previewNeighborIndex]
      : null;
  const topFallback = !previewNbr && state.neighbors.length > 0 ? state.neighbors[0] : null;
  const compared = previewNbr || topFallback;
  const comparedTitle = compared
    ? `#${String(compared.rank).padStart(2, "0")} ${compared.title}`
    : "";
  radarPanel.update({
    sourceRadar: state.source ? state.source.radar : null,
    sourceTitle: state.source ? state.source.title : "",
    neighborRadar: compared ? compared.radar : null,
    neighborTitle: comparedTitle,
    forceBloom,
  });
}

function resolveDominantGenreKey(genreBlend, fallbackGenre = "") {
  const pills = buildGenrePillsData(genreBlend);
  const topNamed = pills.find((p) => p.genre && p.genre !== "Other");
  const candidate = (topNamed && topNamed.genre) || fallbackGenre || "";
  const normalized = normalizeGenreKey(candidate);
  return normalized === "other" ? "" : normalized;
}

function applyGenreTheme(genreBlend, fallbackGenre = "") {
  const themeKey = resolveDominantGenreKey(genreBlend, fallbackGenre);
  if (themeKey) {
    document.documentElement.dataset.genreTheme = themeKey;
  } else {
    delete document.documentElement.dataset.genreTheme;
  }
  bgWave.setTheme(themeKey || "default");
}

function renderActiveStage(entity, { transition = "enter" }) {
  setStageOverlay(null);
  els.stageFooter.hidden = false;
  applyGenreTheme(entity.genreBlend, entity.genre);

  els.stageTitle.textContent = entity.title || "Untitled clip";
  const tooltipParts = [
    entity.title || "Untitled clip",
    entity.artist || null,
    entity.album || null,
    entity.trackId != null ? `ID #${entity.trackId}` : null,
    entity.license || null,
  ].filter(Boolean);
  els.stageTitle.title = tooltipParts.join(" · ");
  els.stageArtist.textContent = entity.artist || "";
  window.requestAnimationFrame(() => {
    syncMarqueeViewport(els.stageTitleViewport);
    syncMarqueeViewport(els.stageArtistViewport);
  });

  if (entity.sourceDurationS && entity.sourceDurationS > 30.5) {
    els.stageLongNotice.textContent = `Analyzed 0:00–${formatTime(entity.analyzedDurationS || 30)} of ${formatTime(entity.sourceDurationS)}`;
    els.stageLongNotice.hidden = false;
  } else {
    els.stageLongNotice.hidden = true;
  }

  const isDegraded = !state.v2ModelReady || !entity.genreBlend || entity.genreBlend.length === 0;
  const pills = renderGenrePills(els.genrePills, entity.genreBlend, isDegraded);
  if (!isDegraded && transition === "enter") {
    animatePillCountUp(els.genrePills);
  }

  els.dnaCanvas.setAttribute("aria-label", formatBlendAriaLabel(pills));

  const readouts = extractReadouts(entity.radar);
  els.readoutTempoVal.textContent = readouts.tempoText;
  els.readoutBrightnessVal.textContent = readouts.brightnessText;
  els.readoutEnergyVal.textContent = readouts.energyText;

  dnaCanvas.setResolved({
    genreBlend: entity.genreBlend,
    degraded: isDegraded,
    tempo: readouts.tempoVal,
    brightness: readouts.brightnessVal,
    transition,
  });

  syncRadarComparison();

  // Dedicated top-right Crimson AI Lyrics card always syncs to the active Stage track
  if (entity.kind === "catalog" && entity.trackId != null) {
    lyricsPanel.setTrack({
      trackId: entity.trackId,
      title: entity.title,
      isUpload: false,
    });
  } else {
    lyricsPanel.setTrack({
      trackId: null,
      sha256: entity.sha256 || null,
      title: entity.title,
      isUpload: true,
    });
  }

  if (state.source && state.source.kind === "catalog" && state.source.trackId != null) {
    state.playedTrackIds.add(state.source.trackId);
  }
  syncFavoriteButton();
  renderLicensesTable();
}

function showStageError(err, retryFn) {
  const msg = (err && err.message) || "Something went wrong.";
  els.errorMessageText.textContent = msg;
  els.errorRetryBtn.hidden = !(err && err.retryable && typeof retryFn === "function");
  state.lastRetryAction = retryFn || null;
  setStageOverlay("error");
  dnaCanvas.setError();
  announceAlert(msg);

  if (player.hasTrack()) {
    player.setDisabled(false);
  }
}

// ==========================================================================
// Loading Catalog Tracks & Uploaded Clips
// ==========================================================================
function setActiveBlobUrl(file) {
  if (state.activeBlobUrl) {
    URL.revokeObjectURL(state.activeBlobUrl);
    state.activeBlobUrl = null;
  }
  if (file) {
    state.activeBlobUrl = URL.createObjectURL(file);
  }
  return state.activeBlobUrl;
}

function applyUploadPayload(payload, file) {
  state.v2ModelReady = Boolean(payload.v2_model_ready);
  state.v3ModelReady = Boolean(payload.v3_model_ready);
  state.v3UploadReady = Boolean(payload.v3_upload_ready);
  const clip = payload.clip || {};
  const blobUrl = setActiveBlobUrl(file);

  state.source = {
    kind: "upload",
    trackId: null,
    sha256: clip.sha256,
    title: clip.filename || file.name || "Uploaded clip",
    artist: "Local audio upload",
    album: "",
    license: "",
    genre: null,
    radar: payload.radar || [],
    genreBlend: payload.genre_blend || [],
    segments: payload.segments || [],
    analyzedDurationS: clip.analyzed_duration_s || 30,
    sourceDurationS: clip.source_duration_s || clip.analyzed_duration_s || 30,
    audioUrl: blobUrl,
    file,
  };
  state.neighbors = payload.neighbors || [];
  state.mode = payload.mode || "audio";
  state.previewNeighborIndex = -1;

  matchesRail.configureControls({
    isUpload: true,
    v2Ready: state.v2ModelReady,
    v3Ready: state.v3ModelReady,
    v3UploadReady: state.v3UploadReady,
  });
  matchesRail.setModeValue(state.mode);
  matchesRail.updateSourceCard({ visible: false });
  matchesRail.renderNeighbors({ neighbors: state.neighbors, mode: state.mode, k: state.k });

  renderActiveStage(state.source, { transition: "enter" });

  player.loadTrack({
    src: state.source.audioUrl,
    title: state.source.title,
    artist: state.source.artist,
    roleLabel: "Uploaded clip",
    cacheKey: `upload_${state.source.sha256}`,
    genreBlend: state.source.genreBlend,
    autoplay: false,
  });
  seekbar.configure({
    duration: state.source.sourceDurationS,
    analyzedDuration: state.source.analyzedDurationS,
    segs: state.source.segments,
    enabled: true,
  });
  player.setNavEnabled({ canPrev: false, canNext: state.neighbors.length > 0 });

  recordHistory({
    kind: "upload",
    title: state.source.title,
    artist: "Uploaded clip",
    trackId: null,
    sha256: state.source.sha256,
    genreSummary: buildGenrePillsData(state.source.genreBlend)
      .slice(0, 2)
      .map((p) => `${p.pct}% ${p.genre}`)
      .join(" · "),
  });

  const pills = buildGenrePillsData(state.source.genreBlend);
  const blendAnnounce =
    pills.length > 0
      ? pills.map((p) => `${p.pct}% ${p.genre}`).join(", ")
      : "audio features only";
  announceStatus(`Analysis complete: ${blendAnnounce}. ${state.neighbors.length} matched tracks.`);
}

function syncPivotCard() {
  const prev = state.pivotStack.length > 0 ? state.pivotStack[state.pivotStack.length - 1] : null;
  if (!prev) {
    matchesRail.updateSourceCard({ visible: false });
    return;
  }
  matchesRail.updateSourceCard({
    visible: true,
    title: prev.title,
    cacheKey: `track_${prev.trackId}`,
    genreBlend: prev.genreBlend,
    fallbackGenre: prev.genre,
  });
}

async function loadCatalogTrack(
  trackId,
  { resetK = true, autoplay = false, preservePivotStack = false } = {}
) {
  switchView("analyze");
  if (resetK) state.k = 10;
  if (!preservePivotStack) {
    state.pivotStack = [];
  }

  const keepPlayingSmooth = autoplay;
  if (!keepPlayingSmooth) {
    setStageOverlay("analyzing");
    dnaCanvas.setScanning();
  }
  matchesRail.showLoading();

  try {
    const payload = await queryTrack({
      trackId,
      mode: state.mode,
      k: state.k,
      excludeSameArtist: state.excludeSameArtist,
      includeDna: true,
    });
    state.v2ModelReady = Boolean(payload.v2_model_ready);
    state.v3ModelReady = Boolean(payload.v3_model_ready);
    state.v3UploadReady = Boolean(payload.v3_upload_ready);
    const q = payload.query;

    setActiveBlobUrl(null);
    state.source = {
      kind: "catalog",
      trackId: q.track_id,
      sha256: q.audio_sha256 || "",
      title: q.title || `Track ${q.track_id}`,
      artist: q.artist_name || "Unknown artist",
      album: q.album_title || "",
      license: q.license || "",
      genre: q.genre || "",
      radar: q.radar || [],
      genreBlend: q.genre_blend || [],
      segments: q.segments || [],
      analyzedDurationS: q.analyzed_duration_s || 30,
      sourceDurationS: q.source_duration_s || q.analyzed_duration_s || 30,
      audioUrl: `/api/audio/${q.track_id}`,
      file: null,
    };
    state.neighbors = payload.neighbors || [];
    state.mode = payload.mode || "audio";
    state.previewNeighborIndex = -1;

    matchesRail.configureControls({
      isUpload: false,
      v2Ready: state.v2ModelReady,
      v3Ready: state.v3ModelReady,
      v3UploadReady: state.v3UploadReady,
    });
    matchesRail.setModeValue(state.mode);
    syncPivotCard();
    matchesRail.renderNeighbors({ neighbors: state.neighbors, mode: state.mode, k: state.k });

    renderActiveStage(state.source, { transition: "enter" });

    player.loadTrack({
      src: state.source.audioUrl,
      title: state.source.title,
      artist: state.source.artist,
      roleLabel: "Active track",
      cacheKey: `track_${state.source.trackId}`,
      genreBlend: state.source.genreBlend,
      fallbackGenre: state.source.genre,
      autoplay,
    });
    seekbar.configure({
      duration: state.source.sourceDurationS,
      analyzedDuration: state.source.analyzedDurationS,
      segs: state.source.segments,
      enabled: true,
    });
    player.setNavEnabled({
      canPrev: state.pivotStack.length > 0,
      canNext: state.neighbors.length > 0,
    });

    recordHistory({
      kind: "catalog",
      trackId: state.source.trackId,
      title: state.source.title,
      artist: state.source.artist,
      genreSummary: state.source.genre,
    });

    const pills = buildGenrePillsData(state.source.genreBlend);
    const summary =
      pills.length > 0
        ? pills.map((p) => `${p.pct}% ${p.genre}`).join(", ")
        : state.source.genre || "audio similarity";
    announceStatus(
      `Loaded ${state.source.title}: ${summary}. ${state.neighbors.length} matched tracks.`
    );
  } catch (err) {
    showStageError(err, () => loadCatalogTrack(trackId, { resetK, autoplay, preservePivotStack }));
    matchesRail.showError(err.message);
  }
}

async function requeryCurrentSource() {
  if (!state.source) return;
  matchesRail.showLoading();

  try {
    if (state.source.kind === "catalog") {
      const payload = await queryTrack({
        trackId: state.source.trackId,
        mode: state.mode,
        k: state.k,
        excludeSameArtist: state.excludeSameArtist,
        includeDna: false,
      });
      state.neighbors = payload.neighbors || [];
    } else if (state.source.kind === "upload") {
      const safeMode = resolveUploadMode();
      state.mode = safeMode;
      const payload = await requeryCachedUpload({
        sha256: state.source.sha256,
        filename: state.source.title,
        mode: safeMode,
        k: state.k,
      });
      state.neighbors = payload.neighbors || [];
    }

    state.previewNeighborIndex = -1;
    syncPivotCard();
    matchesRail.renderNeighbors({ neighbors: state.neighbors, mode: state.mode, k: state.k });
    player.setNavEnabled({
      canPrev: state.pivotStack.length > 0,
      canNext: state.neighbors.length > 0,
    });
    syncRadarComparison();
    renderLicensesTable();
  } catch (err) {
    matchesRail.showError(err.message);
  }
}

function pivotToMatchedTrack(index) {
  if (index < 0 || index >= state.neighbors.length) return;
  const nbr = state.neighbors[index];
  if (state.source && state.source.kind === "catalog" && state.source.trackId !== nbr.track_id) {
    state.pivotStack.push({
      trackId: state.source.trackId,
      title: state.source.title,
      genreBlend: state.source.genreBlend,
      genre: state.source.genre,
    });
    if (state.pivotStack.length > 15) {
      state.pivotStack.shift();
    }
  }

  // Start playing the selected song immediately with zero network wait;
  // loadCatalogTrack will seamlessly populate its own similar tracks without interrupting playback.
  applyGenreTheme(nbr.genre_blend || [], nbr.genre || "");
  player.loadTrack({
    src: `/api/audio/${nbr.track_id}`,
    title: nbr.title || `Track ${nbr.track_id}`,
    artist: nbr.artist_name || "Unknown artist",
    roleLabel: "Active track",
    cacheKey: `track_${nbr.track_id}`,
    genreBlend: nbr.genre_blend || [],
    fallbackGenre: nbr.genre || "",
    autoplay: true,
  });

  loadCatalogTrack(nbr.track_id, {
    resetK: true,
    autoplay: true,
    preservePivotStack: true,
  });
}

function stepBackPivot() {
  if (state.pivotStack.length === 0) return;
  const prev = state.pivotStack.pop();
  const keepPlaying = player.isPlaying();
  loadCatalogTrack(prev.trackId, {
    resetK: true,
    autoplay: keepPlaying,
    preservePivotStack: true,
  });
}

function advanceAutoplayRadio() {
  if (!state.neighbors || state.neighbors.length === 0) return;
  const freshIdx = state.neighbors.findIndex((n) => !state.playedTrackIds.has(n.track_id));
  const nextIdx = freshIdx >= 0 ? freshIdx : 0;
  pivotToMatchedTrack(nextIdx);
}

function canAnimateMotion() {
  return (
    Boolean(window.gsap && typeof window.gsap.fromTo === "function") &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function triggerIconPulse(btnEl, className) {
  if (!btnEl || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  btnEl.classList.remove(className);
  void btnEl.offsetWidth;
  btnEl.classList.add(className);
  btnEl.addEventListener("animationend", () => btnEl.classList.remove(className), { once: true });
}

function moveNavSlider(activeBtn, instant = false) {
  if (!els.navDock || !els.navDockSlider || !activeBtn) return;
  const x = activeBtn.offsetLeft;
  const width = activeBtn.offsetWidth;
  if (width <= 0) return;
  els.navDock.classList.add("has-slider");
  if (instant || !canAnimateMotion()) {
    els.navDockSlider.style.transform = `translateX(${x}px)`;
    els.navDockSlider.style.width = `${width}px`;
    els.navDockSlider.style.opacity = "1";
    return;
  }
  window.gsap.killTweensOf(els.navDockSlider);
  window.gsap.to(els.navDockSlider, {
    x,
    width,
    opacity: 1,
    duration: 0.24,
    ease: "power3.out",
  });
}

function animatePanelPopIn(viewEl) {
  if (!viewEl || !canAnimateMotion()) return;
  const cards = Array.from(viewEl.querySelectorAll(".bento-card"));
  const targets = cards.length > 0 ? cards : [viewEl];
  window.gsap.killTweensOf(targets);
  window.gsap.fromTo(
    targets,
    { opacity: 0, y: 16, scale: 0.975 },
    {
      opacity: 1,
      y: 0,
      scale: 1,
      duration: 0.34,
      stagger: 0.055,
      ease: "back.out(1.25)",
      clearProps: "transform,opacity",
    }
  );
}

function animateVinylGridCascade(listEl) {
  if (!listEl || !canAnimateMotion()) return;
  const cards = Array.from(listEl.querySelectorAll(".vinyl-card")).slice(0, 16);
  if (cards.length === 0) return;
  window.gsap.killTweensOf(cards);
  window.gsap.fromTo(
    cards,
    { opacity: 0, y: 18, scale: 0.93 },
    {
      opacity: 1,
      y: 0,
      scale: 1,
      duration: 0.32,
      stagger: 0.022,
      ease: "back.out(1.3)",
      clearProps: "transform,opacity",
    }
  );
}

function setLyricsFocusMode(enabled) {
  state.lyricsFocused = Boolean(enabled);
  if (els.leftBentoStack) {
    els.leftBentoStack.classList.toggle("is-lyrics-focused", state.lyricsFocused);
  }
  if (els.lyricsFocusBtn) {
    els.lyricsFocusBtn.setAttribute("aria-pressed", state.lyricsFocused ? "true" : "false");
    els.lyricsFocusBtn.setAttribute(
      "aria-label",
      state.lyricsFocused ? "Exit full-screen lyrics focus" : "Expand full-screen lyrics focus"
    );
  }
  const useEl = els.lyricsFocusIcon ? els.lyricsFocusIcon.querySelector("use") : null;
  if (useEl) {
    useEl.setAttribute("href", state.lyricsFocused ? "/icons.svg#icon-collapse" : "/icons.svg#icon-expand");
  }
  if (canAnimateMotion()) {
    const focusTarget = state.lyricsFocused ? els.lyricsCard : els.stage;
    if (focusTarget) {
      window.gsap.killTweensOf(focusTarget);
      window.gsap.fromTo(
        focusTarget,
        { opacity: 0.72, scale: 0.97, y: 10 },
        { opacity: 1, scale: 1, y: 0, duration: 0.32, ease: "back.out(1.35)", clearProps: "transform,opacity" }
      );
    }
  }
  if (!state.lyricsFocused) {
    window.requestAnimationFrame(() => dnaCanvas.resize());
  }
}

if (els.lyricsFocusBtn) {
  els.lyricsFocusBtn.addEventListener("click", () => setLyricsFocusMode(!state.lyricsFocused));
}

if (els.autoplayBtn) {
  els.autoplayBtn.addEventListener("click", () => {
    state.autoplayRadio = !state.autoplayRadio;
    els.autoplayBtn.setAttribute("aria-pressed", state.autoplayRadio ? "true" : "false");
    triggerIconPulse(els.autoplayBtn, "is-spin-pop");
    announceStatus(
      state.autoplayRadio ? "Infinite Similar Radio enabled." : "Infinite Similar Radio paused."
    );
  });
}

if (els.loopBtn) {
  els.loopBtn.addEventListener("click", () => triggerIconPulse(els.loopBtn, "is-spin-pop"));
}

function loadFavoritesFromStorage() {
  try {
    const raw = window.localStorage.getItem(FAVORITES_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) state.favorites = parsed;
    }
  } catch {
    state.favorites = [];
  }
}

function saveFavoritesToStorage() {
  try {
    window.localStorage.setItem(FAVORITES_KEY, JSON.stringify(state.favorites));
  } catch {
    // ignore storage restriction
  }
}

function isCurrentTrackFavorited() {
  if (!state.source || state.source.kind !== "catalog" || state.source.trackId == null) return false;
  return state.favorites.some((f) => f.trackId === state.source.trackId);
}

function syncFavoriteButton() {
  if (!els.favBtn) return;
  const canFav = Boolean(state.source && state.source.kind === "catalog" && state.source.trackId != null);
  const active = canFav && isCurrentTrackFavorited();
  els.favBtn.disabled = !canFav;
  els.favBtn.classList.toggle("is-fav-active", active);
  els.favBtn.setAttribute("aria-pressed", active ? "true" : "false");
  els.favBtn.setAttribute("aria-label", active ? "Remove from Favorites" : "Pin to Favorites");
}

if (els.favBtn) {
  els.favBtn.addEventListener("click", () => {
    if (!state.source || state.source.kind !== "catalog" || state.source.trackId == null) return;
    const tid = state.source.trackId;
    if (isCurrentTrackFavorited()) {
      state.favorites = state.favorites.filter((f) => f.trackId !== tid);
      announceStatus(`Removed ${state.source.title} from Favorites.`);
    } else {
      state.favorites = [
        {
          kind: "catalog",
          trackId: tid,
          title: state.source.title,
          artist: state.source.artist,
          genreSummary: state.source.genre,
          timestamp: "Pinned",
        },
        ...state.favorites.filter((f) => f.trackId !== tid),
      ];
      announceStatus(`Pinned ${state.source.title} to Favorites.`);
    }
    saveFavoritesToStorage();
    syncFavoriteButton();
    triggerIconPulse(els.favBtn, "is-heart-pop");
    if (state.activeView === "history") renderHistoryList();
  });
}

function stepMatch(delta) {
  if (delta > 0 && state.neighbors.length > 0) {
    pivotToMatchedTrack(0);
  } else if (delta < 0 && state.pivotStack.length > 0) {
    stepBackPivot();
  }
}

// ==========================================================================
// Stage Tab Switcher (ONLY 2 Tabs: DNA Wave | 7-Axis Radar)
// ==========================================================================
function switchStageTab(tabName) {
  state.activeStageTab = tabName;
  els.stageTabs.forEach((btn) => {
    const active = btn.dataset.stageTab === tabName;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  });
  for (const [key, panel] of Object.entries(els.stagePanels)) {
    panel.hidden = key !== tabName;
  }
  const activePanel = els.stagePanels[tabName];
  if (activePanel && canAnimateMotion()) {
    window.gsap.killTweensOf(activePanel);
    window.gsap.fromTo(
      activePanel,
      { opacity: 0, y: 12, scale: 0.985 },
      { opacity: 1, y: 0, scale: 1, duration: 0.30, ease: "power3.out", clearProps: "transform,opacity" }
    );
  }
  if (tabName === "dna") {
    dnaCanvas.resize();
  } else if (tabName === "radar") {
    radarPanel.replayBloom();
  }
}

els.stageTabs.forEach((btn, idx) => {
  btn.addEventListener("click", () => switchStageTab(btn.dataset.stageTab));
  btn.addEventListener("keydown", (ev) => {
    const tabs = Array.from(els.stageTabs);
    let next = null;
    if (ev.key === "ArrowRight") next = (idx + 1) % tabs.length;
    else if (ev.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
    else if (ev.key === "Home") next = 0;
    else if (ev.key === "End") next = tabs.length - 1;
    else return;
    ev.preventDefault();
    switchStageTab(tabs[next].dataset.stageTab);
    tabs[next].focus();
  });
});

// ==========================================================================
// Top Pill Nav Dock Navigation
// ==========================================================================
function switchView(viewName) {
  const changed = state.activeView !== viewName;
  state.activeView = viewName;
  for (const [key, panel] of Object.entries(els.views)) {
    panel.hidden = key !== viewName;
  }
  let activePill = null;
  els.navPills.forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("active", active);
    if (active) {
      btn.setAttribute("aria-current", "page");
      activePill = btn;
    } else {
      btn.removeAttribute("aria-current");
    }
  });
  if (activePill) {
    moveNavSlider(activePill, !changed);
  }

  if (viewName === "catalog") renderCatalogPicker();
  if (viewName === "history") renderHistoryList();
  if (viewName === "licenses") renderLicensesTable();
  if (viewName === "analyze") dnaCanvas.resize();

  if (changed && els.views[viewName]) {
    animatePanelPopIn(els.views[viewName]);
  }
}

els.navPills.forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});
els.wordmarkLink.addEventListener("click", (ev) => {
  ev.preventDefault();
  switchView("analyze");
});

// ==========================================================================
// Catalog Search Popover, Direct Track-ID Lookup & Catalog View
// ==========================================================================
let searchTimer = null;
let selectedCatalogGenre = "";

async function runHeaderSearchPopover(queryText) {
  const q = queryText.trim();
  if (!q) {
    els.searchPopover.hidden = true;
    return;
  }
  try {
    const data = await fetchCatalog({ q, limit: 12 });
    els.searchPopover.textContent = "";
    if (!data.tracks || data.tracks.length === 0) {
      const empty = document.createElement("div");
      empty.className = "search-popover-item";
      empty.textContent = /^\d+$/.test(q)
        ? `Press Enter to inspect Track ID #${q}`
        : "No matching catalog tracks.";
      els.searchPopover.appendChild(empty);
    } else {
      for (const item of data.tracks) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "search-popover-item";
        btn.setAttribute("role", "option");

        const left = document.createElement("span");
        left.className = "search-popover-left";
        const t = document.createElement("span");
        t.className = "search-popover-title";
        t.textContent = item.title || `Track ${item.track_id}`;
        const m = document.createElement("span");
        m.className = "search-popover-meta";
        m.textContent = `${item.artist_name || "Unknown"} · #${item.track_id}`;
        left.appendChild(t);
        left.appendChild(m);

        const gPill = document.createElement("span");
        gPill.className = "catalog-genre-pill";
        const gDot = document.createElement("span");
        gDot.className = "genre-dot";
        gDot.style.backgroundColor = getGenreStyle(item.genre).color;
        gDot.setAttribute("aria-hidden", "true");
        const gTxt = document.createElement("span");
        gTxt.textContent = item.genre || "Audio";
        gPill.appendChild(gDot);
        gPill.appendChild(gTxt);

        btn.appendChild(left);
        btn.appendChild(gPill);

        btn.addEventListener("click", () => {
          els.searchPopover.hidden = true;
          els.searchInput.value = "";
          loadCatalogTrack(item.track_id, { autoplay: true });
        });
        els.searchPopover.appendChild(btn);
      }
    }
    els.searchPopover.hidden = false;
    if (canAnimateMotion()) {
      window.gsap.killTweensOf(els.searchPopover);
      window.gsap.fromTo(
        els.searchPopover,
        { opacity: 0, y: -8, scale: 0.96 },
        { opacity: 1, y: 0, scale: 1, duration: 0.22, ease: "back.out(1.6)", clearProps: "transform,opacity" }
      );
    }
  } catch {
    els.searchPopover.hidden = true;
  }
}

els.searchInput.addEventListener("input", () => {
  if (searchTimer) clearTimeout(searchTimer);
  searchTimer = setTimeout(() => runHeaderSearchPopover(els.searchInput.value), 140);
});

document.addEventListener("click", (ev) => {
  if (!els.searchForm.contains(ev.target)) {
    els.searchPopover.hidden = true;
  }
});

els.searchForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (searchTimer) {
    clearTimeout(searchTimer);
    searchTimer = null;
  }
  els.searchPopover.hidden = true;
  els.searchInput.blur();
  const raw = els.searchInput.value.trim();
  if (!raw) return;

  if (/^\d+$/.test(raw)) {
    loadCatalogTrack(Number(raw));
    return;
  }

  try {
    const data = await fetchCatalog({ q: raw, limit: 1 });
    if (data.tracks && data.tracks.length > 0) {
      loadCatalogTrack(data.tracks[0].track_id);
    } else {
      announceStatus(`No catalog track found matching "${raw}".`);
    }
  } catch (err) {
    showStageError(err);
  }
});

function normalizeGenreKey(genreName) {
  const key = String(genreName || "other").trim().toLowerCase();
  const known = new Set([
    "tarab",
    "folk",
    "rock",
    "hip-hop",
    "pop",
    "electronic",
    "international",
    "instrumental",
    "experimental",
  ]);
  return known.has(key) ? key : "other";
}

function buildVinylCover(title) {
  const cover = document.createElement("span");
  cover.className = "vinyl-cover";
  cover.setAttribute("aria-hidden", "true");

  const monogram = document.createElement("span");
  monogram.className = "vinyl-monogram";
  monogram.textContent = (String(title || "T").trim().charAt(0) || "T").toUpperCase();
  cover.appendChild(monogram);

  const bars = document.createElement("span");
  bars.className = "vinyl-bars";
  for (let i = 0; i < 5; i += 1) {
    const bar = document.createElement("span");
    bar.className = "vinyl-bar";
    bars.appendChild(bar);
  }
  cover.appendChild(bars);
  return cover;
}

function createVinylTrackCard({ title, artist, genre, subTag, subTitle = "", compact = false, onClick }) {
  const li = document.createElement("li");
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = compact ? "vinyl-card is-compact" : "vinyl-card";
  btn.dataset.genre = normalizeGenreKey(genre);

  const body = document.createElement("span");
  body.className = "vinyl-body";

  const titleEl = document.createElement("span");
  titleEl.className = "vinyl-title";
  titleEl.textContent = title || "Untitled track";
  titleEl.title = title || "Untitled track";

  const artistEl = document.createElement("span");
  artistEl.className = "vinyl-artist";
  artistEl.textContent = artist || "Unknown artist";

  const footer = document.createElement("span");
  footer.className = "vinyl-footer";

  const genreTag = document.createElement("span");
  genreTag.className = "vinyl-genre-tag";
  const dot = document.createElement("span");
  dot.className = "genre-dot";
  dot.style.backgroundColor = getGenreStyle(genre).color;
  dot.setAttribute("aria-hidden", "true");
  const genreLabel = document.createElement("span");
  genreLabel.textContent = genre || "Audio";
  genreTag.appendChild(dot);
  genreTag.appendChild(genreLabel);

  const subEl = document.createElement("span");
  subEl.className = "vinyl-sub-tag";
  subEl.textContent = subTag || "";
  if (subTitle) subEl.title = subTitle;

  footer.appendChild(genreTag);
  footer.appendChild(subEl);
  body.appendChild(titleEl);
  body.appendChild(artistEl);
  body.appendChild(footer);

  btn.appendChild(buildVinylCover(title));
  btn.appendChild(body);
  btn.addEventListener("click", onClick);
  li.appendChild(btn);
  return li;
}

async function renderCatalogPicker() {
  els.catalogGenreChips.textContent = "";
  const allGenres = ["", ...state.catalogGenres];
  for (const g of allGenres) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `filter-chip${selectedCatalogGenre === g ? " active" : ""}`;
    chip.textContent = g || "All genres";
    chip.addEventListener("click", () => {
      selectedCatalogGenre = g;
      renderCatalogPicker();
    });
    els.catalogGenreChips.appendChild(chip);
  }

  try {
    const data = await fetchCatalog({
      genre: selectedCatalogGenre,
      q: els.catalogFilterInput.value.trim(),
      limit: 200,
    });
    if (els.catalogCountBadge) {
      els.catalogCountBadge.textContent = String(data.tracks.length);
    }
    els.catalogSummary.textContent =
      data.tracks.length === data.total_tracks
        ? `${data.total_tracks} offline FMA tracks. Click any card to analyze and play.`
        : `Showing ${data.tracks.length} of ${data.total_tracks} offline FMA tracks.`;
    els.catalogList.textContent = "";
    const frag = document.createDocumentFragment();
    for (const item of data.tracks) {
      frag.appendChild(
        createVinylTrackCard({
          title: item.title || `Track ${item.track_id}`,
          artist: item.artist_name || "Unknown artist",
          genre: item.genre || "Other",
          subTag: `#${item.track_id}`,
          subTitle: item.license || "Free Music Archive Creative Commons",
          compact: false,
          onClick: () => loadCatalogTrack(item.track_id, { autoplay: true }),
        })
      );
    }
    els.catalogList.appendChild(frag);
    animateVinylGridCascade(els.catalogList);
  } catch (err) {
    els.catalogSummary.textContent = err.message;
  }
}

let catalogFilterTimer = null;
els.catalogFilterInput.addEventListener("input", () => {
  if (catalogFilterTimer) clearTimeout(catalogFilterTimer);
  catalogFilterTimer = setTimeout(renderCatalogPicker, 160);
});

// ==========================================================================
// Session History & Licenses Table
// ==========================================================================
function loadHistoryFromSession() {
  try {
    const raw = window.sessionStorage.getItem(HISTORY_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) state.history = parsed.slice(0, HISTORY_MAX);
    }
  } catch {
    state.history = [];
  }
}

function recordHistory(entry) {
  const stamped = {
    ...entry,
    timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  };
  state.history = [
    stamped,
    ...state.history.filter((h) =>
      entry.kind === "catalog" ? h.trackId !== entry.trackId : h.sha256 !== entry.sha256
    ),
  ].slice(0, HISTORY_MAX);
  try {
    window.sessionStorage.setItem(HISTORY_KEY, JSON.stringify(state.history));
  } catch {
    // ignore
  }
}

function renderHistoryList() {
  const activeItems = state.historyTab === "favorites" ? state.favorites : state.history;
  if (els.historyCountBadge) els.historyCountBadge.textContent = String(activeItems.length);
  if (els.historyStatCount) els.historyStatCount.textContent = String(state.history.length);
  els.historyTabs.forEach((btn) => {
    btn.setAttribute("aria-selected", btn.dataset.historyTab === state.historyTab ? "true" : "false");
  });
  els.historyList.textContent = "";
  if (activeItems.length === 0) {
    const li = document.createElement("li");
    li.className = "rail-empty";
    li.textContent =
      state.historyTab === "favorites"
        ? "No pinned favorites yet. Click the heart in the player dock to save any track."
        : "No tracks analyzed in this session yet.";
    els.historyList.appendChild(li);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const item of activeItems) {
    const primaryGenre = String(item.genreSummary || "Other")
      .split("·")[0]
      .replace(/^\d+%\s*/, "")
      .trim();
    frag.appendChild(
      createVinylTrackCard({
        title: item.title,
        artist: item.kind === "catalog" ? item.artist : "Uploaded clip",
        genre: primaryGenre || "Other",
        subTag: item.timestamp || (item.trackId != null ? `#${item.trackId}` : "UPLOAD"),
        compact: true,
        onClick: () => {
          if (item.kind === "catalog" && item.trackId != null) {
            loadCatalogTrack(item.trackId, { autoplay: true });
          } else {
            switchView("analyze");
          }
        },
      })
    );
  }
  els.historyList.appendChild(frag);
  animateVinylGridCascade(els.historyList);
}

els.historyTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.historyTab = btn.dataset.historyTab || "recent";
    renderHistoryList();
  });
});

if (els.historyOpenCatalogBtn) {
  els.historyOpenCatalogBtn.addEventListener("click", () => switchView("catalog"));
}

els.clearHistoryBtn.addEventListener("click", () => {
  state.history = [];
  try {
    window.sessionStorage.removeItem(HISTORY_KEY);
  } catch {
    // ignore
  }
  renderHistoryList();
});

function renderLicensesTable() {
  els.licensesTbody.textContent = "";
  const rows = [];
  if (state.source) {
    rows.push({
      role: "Source",
      title: state.source.title,
      artist: state.source.artist,
      license: state.source.kind === "upload" ? "Local file (not stored)" : state.source.license || "FMA CC",
    });
  }
  for (const nbr of state.neighbors) {
    rows.push({
      role: `Match #${String(nbr.rank).padStart(2, "0")}`,
      title: nbr.title || `Track ${nbr.track_id}`,
      artist: nbr.artist_name || "Unknown artist",
      license: nbr.license || "FMA CC",
    });
  }

  if (els.licensesCountBadge) {
    els.licensesCountBadge.textContent = String(rows.length);
  }

  if (rows.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.className = "muted";
    td.textContent = "Load a track to list Creative Commons attributions for the active session.";
    tr.appendChild(td);
    els.licensesTbody.appendChild(tr);
    return;
  }

  for (const r of rows) {
    const tr = document.createElement("tr");

    const tdRole = document.createElement("td");
    const roleBadge = document.createElement("span");
    roleBadge.className = "mono-tag";
    roleBadge.textContent = r.role;
    tdRole.appendChild(roleBadge);

    const tdTitle = document.createElement("td");
    tdTitle.textContent = r.title;
    tdTitle.title = r.title;

    const tdArtist = document.createElement("td");
    tdArtist.className = "muted";
    tdArtist.textContent = r.artist;
    tdArtist.title = r.artist;

    const tdLic = document.createElement("td");
    tdLic.className = "col-license-cell";
    const licBadge = document.createElement("span");
    licBadge.className = "license-code-badge";
    licBadge.textContent = formatLicenseShort(r.license);
    licBadge.title = r.license;
    tdLic.appendChild(licBadge);

    tr.appendChild(tdRole);
    tr.appendChild(tdTitle);
    tr.appendChild(tdArtist);
    tr.appendChild(tdLic);
    els.licensesTbody.appendChild(tr);
  }
}

// ==========================================================================
// Stage Action Buttons & Shortcut Dialog
// ==========================================================================
els.sampleTrackBtn.addEventListener("click", () => {
  if (state.catalogTracks.length > 0) {
    loadCatalogTrack(state.catalogTracks[0].track_id);
  }
});

els.errorChooseBtn.addEventListener("click", () => uploadCtrl.openPicker());
els.errorRetryBtn.addEventListener("click", () => {
  if (typeof state.lastRetryAction === "function") state.lastRetryAction();
});

let lastDialogInvoker = null;

function openShortcutsDialog() {
  lastDialogInvoker = document.activeElement;
  els.shortcutsDialog.hidden = false;
  if (canAnimateMotion()) {
    const panel = els.shortcutsDialog.querySelector(".dialog-panel");
    if (panel) {
      window.gsap.killTweensOf(panel);
      window.gsap.fromTo(
        panel,
        { opacity: 0, y: 16, scale: 0.91 },
        { opacity: 1, y: 0, scale: 1, duration: 0.28, ease: "back.out(1.7)", clearProps: "transform,opacity" }
      );
    }
  }
  els.shortcutsCloseBtn.focus();
}

function closeShortcutsDialog() {
  if (els.shortcutsDialog.hidden) return;
  els.shortcutsDialog.hidden = true;
  if (lastDialogInvoker && typeof lastDialogInvoker.focus === "function") {
    lastDialogInvoker.focus();
  }
}

els.shortcutsBtn.addEventListener("click", openShortcutsDialog);
els.shortcutsCloseBtn.addEventListener("click", closeShortcutsDialog);
els.shortcutsDialog.addEventListener("click", (ev) => {
  if (ev.target === els.shortcutsDialog) closeShortcutsDialog();
});

els.shortcutsDialog.addEventListener("keydown", (ev) => {
  if (ev.key !== "Tab") return;
  const focusables = els.shortcutsDialog.querySelectorAll("button, [href], [tabindex]:not([tabindex='-1'])");
  if (focusables.length === 0) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (ev.shiftKey && document.activeElement === first) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && document.activeElement === last) {
    ev.preventDefault();
    first.focus();
  }
});

document.addEventListener("keydown", (ev) => {
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  const inTextInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

  if (ev.key === "Escape") {
    if (state.lyricsFocused) {
      setLyricsFocusMode(false);
      return;
    }
    if (!els.shortcutsDialog.hidden) {
      closeShortcutsDialog();
      return;
    }
    if (!els.searchPopover.hidden) {
      els.searchPopover.hidden = true;
      return;
    }
    uploadCtrl.cancelIfInFlight();
    return;
  }

  if (inTextInput) return;

  if (ev.key === "/") {
    ev.preventDefault();
    els.searchInput.focus();
    els.searchInput.select();
    return;
  }

  if (ev.key === "?") {
    ev.preventDefault();
    if (els.shortcutsDialog.hidden) openShortcutsDialog();
    else closeShortcutsDialog();
    return;
  }

  if (ev.key === "u" || ev.key === "U") {
    ev.preventDefault();
    uploadCtrl.openPicker();
    return;
  }

  if (ev.key === "k" || ev.key === "K") {
    ev.preventDefault();
    player.togglePlay();
    return;
  }

  if (ev.key === " ") {
    const role = document.activeElement ? document.activeElement.getAttribute("role") : "";
    if (tag === "BUTTON" || role === "slider" || role === "tab") return;
    ev.preventDefault();
    player.togglePlay();
    return;
  }

  if (ev.key === "j" || ev.key === "J") {
    ev.preventDefault();
    player.seekBy(-5);
    return;
  }

  if (ev.key === "l" || ev.key === "L") {
    ev.preventDefault();
    player.seekBy(5);
    return;
  }

  if (ev.key === "n" || ev.key === "N") {
    ev.preventDefault();
    stepMatch(1);
    return;
  }

  if (ev.key === "f" || ev.key === "F") {
    ev.preventDefault();
    if (state.activeView === "analyze") setLyricsFocusMode(!state.lyricsFocused);
    return;
  }

  if (ev.key === "p" || ev.key === "P") {
    ev.preventDefault();
    stepMatch(-1);
  }
});

// ==========================================================================
// Bootstrap
// ==========================================================================
async function bootstrap() {
  loadHistoryFromSession();
  loadFavoritesFromStorage();
  const initialPill = document.querySelector(".nav-pill.active");
  if (initialPill) window.requestAnimationFrame(() => moveNavSlider(initialPill, true));
  dnaCanvas.setIdle();
  matchesRail.showEmpty();

  try {
    const catalog = await fetchCatalog({ limit: 80 });
    state.v2ModelReady = Boolean(catalog.v2_model_ready);
    state.v3ModelReady = Boolean(catalog.v3_model_ready);
    state.v3UploadReady = Boolean(catalog.v3_upload_ready);
    state.catalogGenres = catalog.genres || [];
    state.catalogTracks = catalog.tracks || [];

    const initialMode = state.v3ModelReady
      ? "v3_mert"
      : state.v2ModelReady
        ? "cold_start"
        : "audio";
    state.mode = initialMode;
    matchesRail.configureControls({
      isUpload: false,
      v2Ready: state.v2ModelReady,
      v3Ready: state.v3ModelReady,
      v3UploadReady: state.v3UploadReady,
    });
    matchesRail.setModeValue(initialMode);
    renderLicensesTable();
    if (state.catalogTracks.length > 0) {
      loadCatalogTrack(state.catalogTracks[0].track_id, { resetK: true, autoplay: false });
    }
  } catch (err) {
    showStageError(err, bootstrap);
  }
}

// Universal tactile click ripple & spring pop across every interactive button, pill, tab, and card
const CLICK_ANIM_SELECTOR = [
  ".stage-tab",
  ".mode-opt span",
  ".filter-chip",
  ".btn-upload-capsule",
  ".btn-secondary",
  ".btn-show-more",
  ".btn-lyrics-icon",
  ".btn-lyrics-resync",
  ".lyrics-retry-chip",
  ".dock-circle-btn",
  ".transport-circle",
  ".text-link",
  ".match-row-btn",
  ".vinyl-card",
  ".search-popover-item",
].join(", ");

function spawnClickRipple(targetEl, ev) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  if (targetEl.disabled || targetEl.getAttribute("aria-disabled") === "true") return;

  const rect = targetEl.getBoundingClientRect();
  const size = Math.max(rect.width, rect.height, 44);
  const ripple = document.createElement("span");
  ripple.className = "tarb-click-ripple";
  ripple.style.setProperty("--rx", `${(ev.clientX - rect.left).toFixed(1)}px`);
  ripple.style.setProperty("--ry", `${(ev.clientY - rect.top).toFixed(1)}px`);
  ripple.style.setProperty("--rsize", `${Math.round(size)}px`);
  targetEl.appendChild(ripple);
  ripple.addEventListener("animationend", () => ripple.remove(), { once: true });

  targetEl.classList.remove("is-click-pop");
  void targetEl.offsetWidth;
  targetEl.classList.add("is-click-pop");
  targetEl.addEventListener(
    "animationend",
    () => targetEl.classList.remove("is-click-pop"),
    { once: true }
  );
}

document.addEventListener("pointerdown", (ev) => {
  if (ev.button !== 0 || !(ev.target instanceof Element)) return;
  const hit = ev.target.closest(CLICK_ANIM_SELECTOR);
  if (hit) spawnClickRipple(hit, ev);
});

bootstrap();
