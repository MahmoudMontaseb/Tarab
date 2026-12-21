/**
 * Multi-Genre Seekbar (§10):
 * - Builds CSS linear-gradient into --seek-gradient from 5s/2.5s segments
 * - Handles click, pointer-capture drag (50ms throttled audio seek), hover tooltip, keyboard
 * - Rate-limits aria-valuetext updates to <= 1/s during playback
 */

import { formatTime, getGenreStyle } from "./genres.js";

export function createSeekbar({ onSeek, onScrubStart, onScrubSegment, onScrubEnd }) {
  const els = {
    root: document.getElementById("seekbar"),
    track: document.getElementById("seekbar-track"),
    tooltip: document.getElementById("seekbar-tooltip"),
    tipTime: document.getElementById("seek-tip-time"),
    tipBlend: document.getElementById("seek-tip-blend"),
    timeCurrent: document.getElementById("time-current"),
    timeDuration: document.getElementById("time-duration"),
  };

  let durationS = 0;
  let analyzedDurationS = 0;
  let currentTimeS = 0;
  let segments = [];
  let isEnabled = false;
  let isDragging = false;
  let lastAudioSeekMs = 0;
  let lastAriaUpdateMs = 0;

  function findSegmentAt(timeS) {
    if (!segments || segments.length === 0) return null;
    for (const seg of segments) {
      if (timeS >= seg.start_s && timeS <= seg.end_s) {
        return seg;
      }
    }
    if (timeS <= segments[0].start_s) return segments[0];
    if (timeS <= analyzedDurationS + 0.25) return segments[segments.length - 1];
    return null;
  }

  function formatTop2Estimate(seg) {
    if (!seg || !Array.isArray(seg.blend) || seg.blend.length === 0) return "";
    const top2 = seg.blend
      .filter((item) => item.p > 0.01)
      .slice(0, 2)
      .map((item) => `${Math.round(item.p * 100)}% ${item.genre}`);
    return top2.length > 0 ? `≈ ${top2.join(" · ")}` : "";
  }

  function buildGradientCss() {
    if (!segments || segments.length === 0 || durationS <= 0) {
      els.root.classList.add("is-neutral");
      els.root.style.setProperty("--seek-gradient", "linear-gradient(90deg, #3F3F46 0%, #3F3F46 100%)");
      return;
    }

    els.root.classList.remove("is-neutral");
    const stops = [];

    for (const seg of segments) {
      const blend = seg.blend || [];
      if (blend.length === 0) continue;
      const centerS = (seg.start_s + seg.end_s) / 2;
      const pct = Math.max(0, Math.min(100, (centerS / durationS) * 100));
      const c1 = getGenreStyle(blend[0].genre).color;

      if (blend.length >= 2 && (blend[0].p - blend[1].p) < 0.10) {
        const c2 = getGenreStyle(blend[1].genre).color;
        const leftPct = Math.max(0, pct - 2);
        const rightPct = Math.min(100, pct + 2);
        stops.push({ pos: leftPct, color: c1 });
        stops.push({ pos: rightPct, color: c2 });
      } else {
        stops.push({ pos: pct, color: c1 });
      }
    }

    if (stops.length === 0) {
      els.root.classList.add("is-neutral");
      return;
    }

    stops.sort((a, b) => a.pos - b.pos);

    // Beyond analyzed window for long files (> 30s): neutral track (§10.2)
    if (analyzedDurationS > 0 && durationS > analyzedDurationS + 0.5) {
      const cutoffPct = Math.max(0, Math.min(100, (analyzedDurationS / durationS) * 100));
      const lastColor = stops[stops.length - 1].color;
      stops.push({ pos: cutoffPct, color: lastColor });
      stops.push({ pos: Math.min(100, cutoffPct + 0.2), color: "#3F3F46" });
      stops.push({ pos: 100, color: "#3F3F46" });
    }

    const stopStr = stops.map((s) => `${s.color} ${s.pos.toFixed(2)}%`).join(", ");
    els.root.style.setProperty("--seek-gradient", `linear-gradient(90deg, ${stopStr})`);
  }

  function setProgressVisual(timeS) {
    currentTimeS = Math.max(0, Math.min(durationS || 0, timeS));
    const pct = durationS > 0 ? (currentTimeS / durationS) * 100 : 0;
    els.root.style.setProperty("--seek-progress", `${pct.toFixed(3)}%`);
    els.timeCurrent.textContent = formatTime(currentTimeS);

    const now = performance.now();
    if (now - lastAriaUpdateMs >= 1000 || isDragging) {
      lastAriaUpdateMs = now;
      updateAria(currentTimeS);
    }
  }

  function updateAria(timeS) {
    els.root.setAttribute("aria-valuenow", String(Math.round(timeS)));
    if (!isEnabled) {
      els.root.setAttribute("aria-valuetext", "No clip loaded");
      return;
    }
    const seg = findSegmentAt(timeS);
    let blendText = "";
    if (seg && seg.blend && seg.blend.length > 0) {
      const top2 = seg.blend
        .slice(0, 2)
        .map((item) => `${Math.round(item.p * 100)} percent ${item.genre}`)
        .join(", ");
      blendText = `, about ${top2}`;
    }
    els.root.setAttribute(
      "aria-valuetext",
      `${formatTime(timeS)} of ${formatTime(durationS)}${blendText}`
    );
  }

  function getTimeFromClientX(clientX) {
    const rect = els.track.getBoundingClientRect();
    if (rect.width <= 0 || durationS <= 0) return { timeS: 0, ratio: 0 };
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    return { timeS: ratio * durationS, ratio };
  }

  function showHoverAt(clientX) {
    if (!isEnabled || durationS <= 0) return;
    const { timeS, ratio } = getTimeFromClientX(clientX);
    els.root.classList.add("is-hovering");
    els.root.style.setProperty("--seek-hover-x", `${(ratio * 100).toFixed(2)}%`);
    els.tipTime.textContent = formatTime(timeS);
    const seg = findSegmentAt(timeS);
    const est = formatTop2Estimate(seg);
    els.tipBlend.textContent = est || (durationS > analyzedDurationS + 0.5 && timeS > analyzedDurationS ? "Unanalyzed remainder" : "");
    els.tipBlend.hidden = !els.tipBlend.textContent;
    els.tooltip.hidden = false;
  }

  function hideHover() {
    els.root.classList.remove("is-hovering");
    els.tooltip.hidden = true;
  }

  els.root.addEventListener("pointermove", (ev) => {
    if (!isEnabled) return;
    showHoverAt(ev.clientX);
    if (isDragging) {
      const { timeS } = getTimeFromClientX(ev.clientX);
      setProgressVisual(timeS);
      if (typeof onScrubSegment === "function") {
        onScrubSegment(findSegmentAt(timeS));
      }
      const now = performance.now();
      if (now - lastAudioSeekMs >= 50) {
        lastAudioSeekMs = now;
        if (typeof onSeek === "function") onSeek(timeS);
      }
    }
  });

  els.root.addEventListener("pointerleave", () => {
    if (!isDragging) hideHover();
  });

  els.root.addEventListener("pointerdown", (ev) => {
    if (!isEnabled || ev.button !== 0) return;
    isDragging = true;
    els.root.classList.add("is-dragging");
    els.root.setPointerCapture(ev.pointerId);
    if (typeof onScrubStart === "function") onScrubStart();

    const { timeS } = getTimeFromClientX(ev.clientX);
    showHoverAt(ev.clientX);
    setProgressVisual(timeS);
    if (typeof onScrubSegment === "function") {
      onScrubSegment(findSegmentAt(timeS));
    }
    lastAudioSeekMs = performance.now();
    if (typeof onSeek === "function") onSeek(timeS);
  });

  function finishDrag(ev) {
    if (!isDragging) return;
    isDragging = false;
    els.root.classList.remove("is-dragging");
    try {
      els.root.releasePointerCapture(ev.pointerId);
    } catch {
      // ignore if already released
    }
    const { timeS } = getTimeFromClientX(ev.clientX);
    setProgressVisual(timeS);
    updateAria(timeS);
    if (typeof onSeek === "function") onSeek(timeS);
    if (typeof onScrubEnd === "function") onScrubEnd(timeS);
    hideHover();
  }

  els.root.addEventListener("pointerup", finishDrag);
  els.root.addEventListener("pointercancel", finishDrag);

  els.root.addEventListener("keydown", (ev) => {
    if (!isEnabled || durationS <= 0) return;
    let delta = null;
    let target = null;
    if (ev.key === "ArrowLeft" || ev.key === "ArrowDown") delta = -1;
    else if (ev.key === "ArrowRight" || ev.key === "ArrowUp") delta = 1;
    else if (ev.key === "PageDown") delta = -5;
    else if (ev.key === "PageUp") delta = 5;
    else if (ev.key === "Home") target = 0;
    else if (ev.key === "End") target = durationS;
    else return;

    ev.preventDefault();
    const nextTime = target !== null ? target : Math.max(0, Math.min(durationS, currentTimeS + delta));
    setProgressVisual(nextTime);
    updateAria(nextTime);
    if (typeof onSeek === "function") onSeek(nextTime);
  });

  function configure({ duration, analyzedDuration, segs, enabled }) {
    isEnabled = Boolean(enabled);
    durationS = Math.max(0, Number(duration) || 0);
    analyzedDurationS = Math.max(0, Number(analyzedDuration) || durationS);
    segments = Array.isArray(segs) ? segs : [];

    els.root.setAttribute("aria-disabled", isEnabled ? "false" : "true");
    els.root.tabIndex = isEnabled ? 0 : -1;
    els.root.setAttribute("aria-valuemax", String(Math.round(durationS)));
    els.timeDuration.textContent = formatTime(durationS);

    if (!isEnabled) {
      els.root.style.setProperty("--seek-progress", "0%");
      els.timeCurrent.textContent = "0:00";
      els.root.classList.add("is-neutral");
      hideHover();
    } else {
      buildGradientCss();
    }
    updateAria(currentTimeS);
  }

  function updateDuration(newDuration) {
    if (!Number.isFinite(newDuration) || newDuration <= 0) return;
    durationS = newDuration;
    els.root.setAttribute("aria-valuemax", String(Math.round(durationS)));
    els.timeDuration.textContent = formatTime(durationS);
    buildGradientCss();
  }

  function updateTime(timeS) {
    if (isDragging) return;
    setProgressVisual(timeS);
  }

  return {
    configure,
    updateDuration,
    updateTime,
    findSegmentAt,
    isDragging: () => isDragging,
  };
}
