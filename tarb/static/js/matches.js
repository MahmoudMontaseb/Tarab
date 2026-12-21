/**
 * Bottom-Right Matched Tracks Bento Card:
 * - Single-row Acid Lime pill mode selector + Acid Lime toggle switch
 * - Clean rows: rank + untruncated title — bold % + unified Acid Lime match progress bar on EVERY row
 * - Roving tabindex (ArrowUp/ArrowDown/Home/End), Pinned Source Card, Show 10 more
 */

import { computeMatchPercent, formatMatchTooltipMetric, paintDnaChip } from "./genres.js";

const MODE_LABELS = Object.freeze({
  audio: "Audio (v1) mode",
  fused: "Audio + Genre mode",
  cold_start: "Genre-aware (v2 · Supervised) mode",
  v3_mert: "Deep Audio (v3 · MERT-330M) mode",
});

export function createMatchesRail({
  onSelectNeighbor,
  onPreviewNeighbor,
  onBackToSource,
  onModeChange,
  onExcludeArtistChange,
  onShowMore,
  onClearFilters,
  onRetry,
}) {
  const els = {
    countChip: document.getElementById("matches-count"),
    modeRadios: document.querySelectorAll('input[name="retrieval-mode"]'),
    modeFusedOption: document.getElementById("mode-fused-option"),
    modeV2Option: document.getElementById("mode-v2-option"),
    modeV3Option: document.getElementById("mode-v3-option"),
    excludeArtistRow: document.getElementById("exclude-artist-row"),
    excludeArtistToggle: document.getElementById("exclude-artist-toggle"),
    sourceCard: document.getElementById("source-card"),
    sourceCardChip: document.getElementById("source-card-chip"),
    sourceCardTitle: document.getElementById("source-card-title"),
    backToSourceBtn: document.getElementById("back-to-source-btn"),
    emptyState: document.getElementById("rail-empty"),
    noMatchesState: document.getElementById("rail-no-matches"),
    clearFiltersBtn: document.getElementById("clear-filters-btn"),
    errorState: document.getElementById("rail-error"),
    errorText: document.getElementById("rail-error-text"),
    retryBtn: document.getElementById("rail-retry-btn"),
    skeletons: document.getElementById("rail-skeletons"),
    list: document.getElementById("matches-list"),
    footer: document.getElementById("rail-footer"),
    showMoreBtn: document.getElementById("show-more-btn"),
  };

  let currentNeighbors = [];
  let currentMode = "audio";
  let currentK = 10;

  function initSkeletons() {
    els.skeletons.textContent = "";
    for (let i = 0; i < 6; i += 1) {
      const row = document.createElement("div");
      row.className = "skeleton-row";
      for (const cls of ["skel-rank", "skel-title", "skel-bar"]) {
        const box = document.createElement("div");
        box.className = `skel-box ${cls}`;
        row.appendChild(box);
      }
      els.skeletons.appendChild(row);
    }
  }
  initSkeletons();

  function getMode() {
    for (const r of els.modeRadios) {
      if (r.checked) return r.value;
    }
    return "audio";
  }

  function setModeValue(mode) {
    currentMode = mode;
    for (const r of els.modeRadios) {
      r.checked = r.value === mode;
    }
  }

  function configureControls({ isUpload, v2Ready, v3Ready = false, v3UploadReady = false }) {
    const showV3 = isUpload ? Boolean(v3UploadReady) : Boolean(v3Ready);
    els.modeFusedOption.hidden = Boolean(isUpload);
    els.modeV2Option.hidden = !Boolean(v2Ready);
    if (els.modeV3Option) {
      els.modeV3Option.hidden = !showV3;
    }
    els.excludeArtistRow.hidden = Boolean(isUpload);

    if (isUpload && getMode() === "fused") {
      setModeValue(v2Ready ? "cold_start" : "audio");
    }
    if (!v2Ready && getMode() === "cold_start") {
      setModeValue("audio");
    }
    if (!showV3 && getMode() === "v3_mert") {
      setModeValue(v2Ready ? "cold_start" : "audio");
    }
  }

  function showLoading() {
    els.countChip.textContent = "—";
    els.emptyState.hidden = true;
    els.noMatchesState.hidden = true;
    els.errorState.hidden = true;
    els.list.hidden = true;
    els.footer.hidden = true;
    els.skeletons.hidden = false;
  }

  function showEmpty() {
    currentNeighbors = [];
    els.countChip.textContent = "—";
    els.skeletons.hidden = true;
    els.noMatchesState.hidden = true;
    els.errorState.hidden = true;
    els.list.hidden = true;
    els.footer.hidden = true;
    els.sourceCard.hidden = true;
    els.emptyState.hidden = false;
  }

  function showError(message) {
    els.skeletons.hidden = true;
    els.emptyState.hidden = true;
    els.noMatchesState.hidden = true;
    els.errorText.textContent = message || "Unable to load matched tracks.";
    els.errorState.hidden = false;
  }

  function updateSourceCard({ visible, title, cacheKey, genreBlend, fallbackGenre }) {
    els.sourceCard.hidden = !visible;
    if (visible) {
      els.sourceCardTitle.textContent = title || "Source clip";
      els.sourceCardTitle.title = title || "Source clip";
      paintDnaChip(els.sourceCardChip, cacheKey, genreBlend, fallbackGenre);
    }
  }

  function syncRowTabOrder() {
    const buttons = els.list.querySelectorAll(".match-row-btn");
    buttons.forEach((btn, idx) => {
      btn.tabIndex = idx === 0 ? 0 : -1;
    });
  }

  function renderNeighbors({ neighbors, mode, k }) {
    currentNeighbors = Array.isArray(neighbors) ? neighbors : [];
    currentMode = mode || getMode();
    currentK = k || 10;

    els.skeletons.hidden = true;
    els.emptyState.hidden = true;
    els.errorState.hidden = true;

    if (currentNeighbors.length === 0) {
      els.countChip.textContent = "0";
      els.list.hidden = true;
      els.footer.hidden = true;
      els.noMatchesState.hidden = false;
      return;
    }

    els.noMatchesState.hidden = true;
    els.list.hidden = false;
    els.countChip.textContent = String(currentNeighbors.length);
    els.list.textContent = "";

    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const modeLabel = MODE_LABELS[currentMode] || "Audio (v1) mode";

    currentNeighbors.forEach((item, idx) => {
      const li = document.createElement("li");
      li.className = "match-li";

      const rankStr = String(item.rank).padStart(2, "0");
      const matchPct = computeMatchPercent(item.cosine_similarity);
      const matchPctLabel = matchPct.toFixed(1);
      const metricNote = formatMatchTooltipMetric(item.cosine_similarity);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "match-row-btn";
      btn.tabIndex = idx === 0 ? 0 : -1;
      btn.dataset.index = String(idx);

      btn.setAttribute(
        "aria-label",
        `${rankStr}. ${item.title || `Track ${item.track_id}`} by ${item.artist_name || "Unknown artist"}, ${matchPctLabel} percent match`
      );
      btn.title = `${item.artist_name || "Unknown artist"} · ${metricNote} · ${modeLabel} · ${item.license || "FMA CC"}`;

      // Rank / Play / EQ column
      const rankCol = document.createElement("span");
      rankCol.className = "match-rank-col";
      rankCol.setAttribute("aria-hidden", "true");

      const rankNum = document.createElement("span");
      rankNum.className = "match-rank-num";
      rankNum.textContent = rankStr;

      const playGlyph = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      playGlyph.setAttribute("class", "match-play-glyph");
      const useEl = document.createElementNS("http://www.w3.org/2000/svg", "use");
      useEl.setAttribute("href", "/icons.svg#icon-play");
      playGlyph.appendChild(useEl);

      const eqGlyph = document.createElement("span");
      eqGlyph.className = "match-eq-glyph";
      for (let b = 0; b < 3; b += 1) {
        const bar = document.createElement("span");
        bar.className = "match-eq-bar";
        eqGlyph.appendChild(bar);
      }

      rankCol.appendChild(rankNum);
      rankCol.appendChild(playGlyph);
      rankCol.appendChild(eqGlyph);

      // Clean Track Title + Right-Aligned Tabular Match % (Zero Em-Dashes)
      const titlePct = document.createElement("span");
      titlePct.className = "match-title-pct";
      const titleEl = document.createElement("span");
      titleEl.className = "match-title";
      titleEl.textContent = item.title || `Track ${item.track_id}`;
      const pctEl = document.createElement("span");
      pctEl.className = "match-pct";
      pctEl.textContent = `${matchPctLabel}%`;
      titlePct.appendChild(titleEl);
      titlePct.appendChild(pctEl);

      // Unified Acid Lime #CCFF00 match progress bar on EVERY row
      const meter = document.createElement("span");
      meter.className = "match-meter";
      meter.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.className = "match-meter-fill";
      fill.style.setProperty("--match-w", `${matchPct}%`);
      meter.appendChild(fill);

      btn.appendChild(rankCol);
      btn.appendChild(titlePct);
      btn.appendChild(meter);

      btn.addEventListener("mouseenter", () => {
        if (typeof onPreviewNeighbor === "function") onPreviewNeighbor(idx);
      });
      btn.addEventListener("focus", () => {
        if (typeof onPreviewNeighbor === "function") onPreviewNeighbor(idx);
      });
      btn.addEventListener("click", () => {
        if (typeof onSelectNeighbor === "function") {
          onSelectNeighbor(idx);
        }
      });

      li.appendChild(btn);
      els.list.appendChild(li);

      if (!reducedMotion && idx < 10 && window.gsap && typeof window.gsap.fromTo === "function") {
        window.gsap.fromTo(
          li,
          { opacity: 0, y: 6 },
          { opacity: 1, y: 0, duration: 0.28, delay: idx * 0.035, ease: "power2.out", clearProps: "transform" }
        );
      }
    });

    const canShowMore = currentK < 50 && currentNeighbors.length >= currentK;
    els.footer.hidden = !canShowMore;
    syncRowTabOrder();
  }

    els.list.addEventListener("mouseleave", () => {
      if (typeof onPreviewNeighbor === "function") onPreviewNeighbor(-1);
    });

    els.list.addEventListener("keydown", (ev) => {
    const buttons = Array.from(els.list.querySelectorAll(".match-row-btn"));
    if (buttons.length === 0) return;
    const currentIdx = buttons.indexOf(document.activeElement);
    if (currentIdx === -1) return;

    let targetIdx = null;
    if (ev.key === "ArrowDown") targetIdx = Math.min(buttons.length - 1, currentIdx + 1);
    else if (ev.key === "ArrowUp") targetIdx = Math.max(0, currentIdx - 1);
    else if (ev.key === "Home") targetIdx = 0;
    else if (ev.key === "End") targetIdx = buttons.length - 1;
    else return;

    ev.preventDefault();
    buttons[currentIdx].tabIndex = -1;
    buttons[targetIdx].tabIndex = 0;
    buttons[targetIdx].focus();
  });

  for (const radio of els.modeRadios) {
    radio.addEventListener("change", () => {
      if (radio.checked && typeof onModeChange === "function") {
        onModeChange(radio.value);
      }
    });
  }

  els.excludeArtistToggle.addEventListener("change", () => {
    if (typeof onExcludeArtistChange === "function") {
      onExcludeArtistChange(els.excludeArtistToggle.checked);
    }
  });

  els.backToSourceBtn.addEventListener("click", () => {
    if (typeof onBackToSource === "function") onBackToSource();
  });

  els.showMoreBtn.addEventListener("click", () => {
    if (typeof onShowMore === "function") onShowMore();
  });

  els.clearFiltersBtn.addEventListener("click", () => {
    els.excludeArtistToggle.checked = false;
    if (typeof onClearFilters === "function") onClearFilters();
  });

  els.retryBtn.addEventListener("click", () => {
    if (typeof onRetry === "function") onRetry();
  });

  return {
    getMode,
    setModeValue,
    isExcludeSameArtist: () => els.excludeArtistToggle.checked,
    configureControls,
    showLoading,
    showEmpty,
    showError,
    renderNeighbors,
    updateSourceCard,
  };
}
