/**
 * Seven-Axis Acoustic Radar with Live Radial Bloom & Morph Animation:
 * - Source/Query track (2px solid #F4F4F5) vs Matched Neighbor (2px dashed #CCFF00 Acid Lime)
 * - Staggered per-axis radial bloom out from center on track load or tab reveal
 * - Smooth geometric morph when switching modes (v1/v2/v3) or hovering neighbor rows
 * - Subtle live audio-reactive breathing pulse while music plays
 */

import { formatNumberWithCommas } from "./genres.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const CX = 240;
const CY = 170;
const RADIUS = 104;

function polarPoint(angleRad, r) {
  return [CX + r * Math.cos(angleRad), CY + r * Math.sin(angleRad)];
}

export function formatRadarRawValue(axis) {
  if (!axis || typeof axis.raw_value !== "number") return "—";
  const val = axis.raw_value;
  if (axis.unit === "Hz") return `${formatNumberWithCommas(val)} Hz`;
  if (axis.unit === "BPM") return `${Math.round(val)} BPM`;
  if (axis.unit === "RMS") return `${val.toFixed(3)} RMS`;
  if (axis.unit === "dB") return `${val.toFixed(1)} dB`;
  if (axis.unit === "rate") return `${val.toFixed(4)} /smp`;
  return `${val.toFixed(3)} ${axis.unit}`;
}

export function createRadarPanel() {
  const els = {
    gridRings: document.getElementById("radar-grid-rings"),
    polySource: document.getElementById("radar-poly-source"),
    polyNeighbor: document.getElementById("radar-poly-neighbor"),
    dotsSource: document.getElementById("radar-dots-source"),
    dotsNeighbor: document.getElementById("radar-dots-neighbor"),
    labels: document.getElementById("radar-labels"),
    tbody: document.getElementById("radar-tbody"),
    sourceLabel: document.getElementById("radar-source-label"),
    neighborLabel: document.getElementById("radar-neighbor-label"),
    hint: document.getElementById("radar-hint"),
    svg: document.getElementById("radar-svg"),
  };

  let gridAxisCount = 0;
  let lastSourceKey = "";
  let hasSourceData = false;
  let hasNeighborData = false;
  let audioEnergy = 0;
  let livePhase = 0;
  const sourceAnim = Array.from({ length: 7 }, () => ({ v: 0 }));
  const neighborAnim = Array.from({ length: 7 }, () => ({ v: 0 }));
  let lastSourceTarget = [];
  let lastNeighborTarget = [];

  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function drawGrid(axes) {
    const count = axes.length;
    if (!count || count === gridAxisCount) return;
    gridAxisCount = count;
    els.gridRings.textContent = "";
    els.labels.textContent = "";

    for (const ring of [0.25, 0.5, 0.75, 1.0]) {
      const pts = [];
      for (let i = 0; i < count; i += 1) {
        const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
        const [x, y] = polarPoint(ang, RADIUS * ring);
        pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      }
      const poly = document.createElementNS(SVG_NS, "polygon");
      poly.setAttribute("points", pts.join(" "));
      poly.setAttribute("fill", "none");
      poly.setAttribute("stroke", "rgba(255,255,255,0.11)");
      poly.setAttribute("stroke-width", "1");
      els.gridRings.appendChild(poly);
    }

    for (let i = 0; i < count; i += 1) {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
      const [x2, y2] = polarPoint(ang, RADIUS);
      const spoke = document.createElementNS(SVG_NS, "line");
      spoke.setAttribute("x1", String(CX));
      spoke.setAttribute("y1", String(CY));
      spoke.setAttribute("x2", x2.toFixed(1));
      spoke.setAttribute("y2", y2.toFixed(1));
      spoke.setAttribute("stroke", "rgba(255,255,255,0.11)");
      spoke.setAttribute("stroke-width", "1");
      els.gridRings.appendChild(spoke);

      const [lx, ly] = polarPoint(ang, RADIUS + 20);
      const text = document.createElementNS(SVG_NS, "text");
      text.setAttribute("x", lx.toFixed(1));
      text.setAttribute("y", (ly + 4).toFixed(1));
      text.setAttribute("text-anchor", lx < CX - 10 ? "end" : lx > CX + 10 ? "start" : "middle");
      text.setAttribute("font-size", "11");
      text.setAttribute("font-weight", "700");
      text.setAttribute("letter-spacing", "0.06em");
      text.setAttribute("fill", "#9898A6");
      text.textContent = axes[i].label.toUpperCase();

      const title = document.createElementNS(SVG_NS, "title");
      title.textContent = axes[i].description || axes[i].label;
      text.appendChild(title);
      els.labels.appendChild(text);
    }
  }

  function ensureDotElements(dotsEl, count, dotClass) {
    while (dotsEl.childNodes.length > count) {
      dotsEl.removeChild(dotsEl.lastChild);
    }
    while (dotsEl.childNodes.length < count) {
      const dot = document.createElementNS(SVG_NS, "circle");
      dot.setAttribute("r", "3.2");
      dot.setAttribute("class", dotClass);
      dotsEl.appendChild(dot);
    }
  }

  function paintSeriesFromNorms(norms, polyEl, dotsEl, dotClass, pulseAmp = 0) {
    if (!norms || norms.length === 0) {
      polyEl.setAttribute("points", "");
      dotsEl.textContent = "";
      return;
    }
    const count = norms.length;
    ensureDotElements(dotsEl, count, dotClass);
    const pts = [];
    for (let i = 0; i < count; i += 1) {
      const ang = -Math.PI / 2 + (2 * Math.PI * i) / count;
      const harmonic = pulseAmp > 0 ? Math.sin(livePhase + i * 1.15) * pulseAmp : 0;
      const norm = Math.max(0.02, Math.min(1.04, norms[i] + harmonic));
      const [x, y] = polarPoint(ang, RADIUS * norm);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      const dot = dotsEl.childNodes[i];
      dot.setAttribute("cx", x.toFixed(1));
      dot.setAttribute("cy", y.toFixed(1));
    }
    polyEl.setAttribute("points", pts.join(" "));
  }

  function repaintGeometry() {
    if (!hasSourceData) return;
    const pulse = !prefersReducedMotion() && audioEnergy > 0.01 ? audioEnergy * 0.032 : 0;
    paintSeriesFromNorms(
      sourceAnim.map((o) => o.v),
      els.polySource,
      els.dotsSource,
      "radar-dot-source",
      pulse
    );
    if (hasNeighborData) {
      paintSeriesFromNorms(
        neighborAnim.map((o) => o.v),
        els.polyNeighbor,
        els.dotsNeighbor,
        "radar-dot-neighbor",
        pulse * 0.65
      );
    } else {
      els.polyNeighbor.setAttribute("points", "");
      els.dotsNeighbor.textContent = "";
    }
  }

  function animateNormArray(animSlots, targetNorms, fromCenter = false) {
    const useGsap = !prefersReducedMotion() && window.gsap && typeof window.gsap.to === "function";
    for (let i = 0; i < targetNorms.length && i < animSlots.length; i += 1) {
      const slot = animSlots[i];
      if (useGsap && typeof window.gsap.killTweensOf === "function") {
        window.gsap.killTweensOf(slot);
      }
      if (!useGsap) {
        slot.v = targetNorms[i];
        continue;
      }
      if (fromCenter) {
        slot.v = 0.03;
      }
      window.gsap.to(slot, {
        v: targetNorms[i],
        duration: fromCenter ? 0.72 : 0.44,
        delay: fromCenter ? i * 0.042 : i * 0.015,
        ease: fromCenter ? "back.out(1.3)" : "power3.out",
        onUpdate: repaintGeometry,
      });
    }
    repaintGeometry();
  }

  function renderTable(sourceRadar, neighborRadar) {
    els.tbody.textContent = "";
    if (!sourceRadar || sourceRadar.length === 0) return;

    for (let i = 0; i < sourceRadar.length; i += 1) {
      const src = sourceRadar[i];
      const nbr = neighborRadar ? neighborRadar[i] : null;
      const tr = document.createElement("tr");

      const tdAxis = document.createElement("td");
      tdAxis.textContent = src.label;
      tdAxis.title = src.description || "";
      tr.appendChild(tdAxis);

      const tdSrc = document.createElement("td");
      tdSrc.className = "mono-col";
      tdSrc.textContent = formatRadarRawValue(src);
      tr.appendChild(tdSrc);

      const tdNbr = document.createElement("td");
      tdNbr.className = nbr ? "mono-col" : "mono-col muted";
      tdNbr.textContent = nbr ? formatRadarRawValue(nbr) : "—";
      tr.appendChild(tdNbr);

      const tdNorm = document.createElement("td");
      tdNorm.className = "mono-col muted";
      const srcPct = Math.round((Number(src.normalized) || 0) * 100);
      if (nbr) {
        const nbrPct = Math.round((Number(nbr.normalized) || 0) * 100);
        tdNorm.textContent = `${srcPct}% · ${nbrPct}%`;
      } else {
        tdNorm.textContent = `${srcPct}%`;
      }
      tr.appendChild(tdNorm);

      els.tbody.appendChild(tr);
    }
  }

  function update({ sourceRadar, sourceTitle, neighborRadar, neighborTitle, forceBloom = false }) {
    if (!sourceRadar || sourceRadar.length === 0) {
      hasSourceData = false;
      hasNeighborData = false;
      gridAxisCount = 0;
      lastSourceKey = "";
      els.gridRings.textContent = "";
      els.labels.textContent = "";
      els.polySource.setAttribute("points", "");
      els.polyNeighbor.setAttribute("points", "");
      els.dotsSource.textContent = "";
      els.dotsNeighbor.textContent = "";
      els.tbody.textContent = "";
      els.hint.hidden = false;
      els.hint.textContent = "Analyze a clip or select a catalog track to inspect its 7-axis acoustic profile.";
      return;
    }

    drawGrid(sourceRadar);
    hasSourceData = true;
    hasNeighborData = Boolean(neighborRadar && neighborRadar.length > 0);

    const srcTargets = sourceRadar.map((a) => Math.max(0, Math.min(1, Number(a.normalized) || 0)));
    const nbrTargets = hasNeighborData
      ? neighborRadar.map((a) => Math.max(0, Math.min(1, Number(a.normalized) || 0)))
      : [];

    const sourceSignature = `${sourceTitle}:${srcTargets.map((n) => n.toFixed(3)).join(",")}`;
    const isNewSource = forceBloom || sourceSignature !== lastSourceKey;
    lastSourceKey = sourceSignature;
    lastSourceTarget = srcTargets;
    lastNeighborTarget = nbrTargets;

    animateNormArray(sourceAnim, srcTargets, isNewSource);
    if (hasNeighborData) {
      animateNormArray(neighborAnim, nbrTargets, isNewSource);
    } else {
      repaintGeometry();
    }

    renderTable(sourceRadar, neighborRadar);

    els.sourceLabel.textContent = sourceTitle ? `Active: ${sourceTitle}` : "Active track";
    if (hasNeighborData) {
      els.neighborLabel.textContent = neighborTitle
        ? `Match: ${neighborTitle}`
        : "Matched Neighbor";
      els.hint.hidden = true;
      els.svg.setAttribute(
        "aria-label",
        `Seven-axis radar comparing ${sourceTitle || "active track"} against ${neighborTitle || "matched neighbor"}`
      );
    } else {
      els.neighborLabel.textContent = "Matched Neighbor";
      els.hint.hidden = false;
      els.hint.textContent = "Hover any matched track on the right to compare profiles.";
      els.svg.setAttribute("aria-label", `Seven-axis radar for ${sourceTitle || "active track"}`);
    }
  }

  function replayBloom() {
    if (!hasSourceData || lastSourceTarget.length === 0) return;
    animateNormArray(sourceAnim, lastSourceTarget, true);
    if (hasNeighborData && lastNeighborTarget.length > 0) {
      animateNormArray(neighborAnim, lastNeighborTarget, true);
    }
  }

  function tickLivePulse(normalizedRms) {
    audioEnergy = Number(normalizedRms) || 0;
    if (!hasSourceData || audioEnergy <= 0.008) return;
    livePhase += 0.065 + audioEnergy * 0.08;
    repaintGeometry();
  }

  return { update, replayBloom, tickLivePulse };
}
