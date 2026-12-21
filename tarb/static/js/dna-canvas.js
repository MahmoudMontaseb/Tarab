/**
 * Real-Time 3D Perspective Twisted Volumetric Ribbon Mesh (Canvas 2D)
 * - 100% transparent background (floats directly on #131318 Bento card)
 * - ZERO inner box, ZERO floor reflection, ZERO vertical white playhead line
 * - 112-segment smooth helical curves, strong Z-axis perspective depth & thickness scaling
 * - 3D studio key-light specular crest highlights + painter's-algorithm depth sorting
 * - Ultra-smooth idle breathing when paused; full 4-band Web Audio FFT reactivity when playing
 */

import { buildGenrePillsData, getGenreStyle } from "./genres.js";

const EASE_FNS = {
  linear: (t) => t,
  "power2.out": (t) => 1 - Math.pow(1 - t, 2),
  "power3.out": (t) => 1 - Math.pow(1 - t, 3),
};

function createMotionDriver() {
  const activeTweens = new Set();
  const listeners = new Set();
  let rafId = null;
  let lastTimeMs = 0;
  let usingGsap = false;
  let gsapCallback = null;

  function stepFallback(nowMs) {
    rafId = null;
    const dtSec = lastTimeMs > 0 ? Math.min(0.05, (nowMs - lastTimeMs) / 1000) : 1 / 60;
    lastTimeMs = nowMs;

    for (const tw of Array.from(activeTweens)) {
      if (nowMs < tw.startMs) continue;
      const elapsed = (nowMs - tw.startMs) / 1000;
      const rawT = tw.duration > 0 ? Math.min(1, elapsed / tw.duration) : 1;
      const eased = (EASE_FNS[tw.ease] || EASE_FNS["power2.out"])(rawT);
      for (const key of tw.keys) {
        tw.target[key] = tw.from[key] + (tw.to[key] - tw.from[key]) * eased;
      }
      if (typeof tw.onUpdate === "function") tw.onUpdate();
      if (rawT >= 1) {
        activeTweens.delete(tw);
        if (typeof tw.onComplete === "function") tw.onComplete();
      }
    }

    for (const fn of listeners) {
      fn(nowMs / 1000, dtSec);
    }

    if (listeners.size > 0 || activeTweens.size > 0) {
      rafId = window.requestAnimationFrame(stepFallback);
    }
  }

  function ensureRunning() {
    if (window.gsap && window.gsap.ticker) {
      if (!usingGsap) {
        usingGsap = true;
        if (rafId !== null) {
          window.cancelAnimationFrame(rafId);
          rafId = null;
        }
        gsapCallback = (timeSec, deltaMs) => {
          const dtSec = Math.min(0.05, (deltaMs || 16.67) / 1000);
          for (const fn of listeners) {
            fn(timeSec, dtSec);
          }
        };
        window.gsap.ticker.add(gsapCallback);
      }
      return;
    }
    if (rafId === null && (listeners.size > 0 || activeTweens.size > 0)) {
      lastTimeMs = performance.now();
      rafId = window.requestAnimationFrame(stepFallback);
    }
  }

  function addTick(fn) {
    listeners.add(fn);
    ensureRunning();
  }

  function removeTick(fn) {
    listeners.delete(fn);
    if (listeners.size === 0 && activeTweens.size === 0) {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (usingGsap && gsapCallback && window.gsap && window.gsap.ticker) {
        window.gsap.ticker.remove(gsapCallback);
        usingGsap = false;
        gsapCallback = null;
      }
    }
  }

  function tween(target, props) {
    if (window.gsap && typeof window.gsap.to === "function") {
      return window.gsap.to(target, props);
    }
    const duration = Number(props.duration) || 0;
    const delay = Number(props.delay) || 0;
    const ease = props.ease || "power2.out";
    const onUpdate = props.onUpdate;
    const onComplete = props.onComplete;
    const skipKeys = new Set(["duration", "delay", "ease", "onUpdate", "onComplete"]);
    const keys = [];
    const from = {};
    const to = {};

    for (const [k, v] of Object.entries(props)) {
      if (skipKeys.has(k) || typeof v !== "number") continue;
      keys.push(k);
      from[k] = Number(target[k]) || 0;
      to[k] = v;
    }

    for (const existing of Array.from(activeTweens)) {
      if (existing.target === target) {
        existing.keys = existing.keys.filter((k) => !keys.includes(k));
        if (existing.keys.length === 0) activeTweens.delete(existing);
      }
    }

    if (duration <= 0 && delay <= 0) {
      for (const k of keys) target[k] = to[k];
      if (typeof onUpdate === "function") onUpdate();
      if (typeof onComplete === "function") onComplete();
      return;
    }

    const tw = {
      target,
      keys,
      from,
      to,
      duration,
      ease,
      startMs: performance.now() + delay * 1000,
      onUpdate,
      onComplete,
    };
    activeTweens.add(tw);
    ensureRunning();
  }

  return { addTick, removeTick, tween };
}

const FALLBACK_RIBBON_RGBS = [
  [245, 158, 11], // Warm Gold
  [255, 85, 66],  // Vermilion
  [196, 248, 42], // Acid Lime
  [76, 194, 255], // Cerulean
];

export function createDnaCanvas(canvasEl) {
  const ctx = canvasEl.getContext("2d");
  const motion = createMotionDriver();
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  let width = 0;
  let height = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let isVisible = true;
  let isLoopActive = false;

  // High-resolution smooth spline subdivision with adaptive performance guard
  let slowFrameStreak = 0;
  let segCount = 112;

  let mode = "idle"; // idle | drag | uploading | scanning | resolved | degraded | error
  let playbackState = "idle";
  let tempoBpm = 120;
  let brightnessHz = 2000;
  let audioBands = { rms: 0, bass: 0, lowMid: 0, highMid: 0, treble: 0 };

  const anim = {
    velocityScale: 0.28, // Smooth idle breathing drift even before pressing Play
    flattenScale: 1.0,
    phaseClock: 0.55,
    breatheClock: 0.0,
    scanPhase: 0.0,
  };

  let ribbons = [];
  let clipWeightsByGenre = new Map();
  let targetWeightsByGenre = new Map();
  let weightLerpTau = 0.32;

  function isReducedMotion() {
    return reducedMotionQuery.matches;
  }

  function resize() {
    const rect = canvasEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    width = rect.width;
    height = rect.height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvasEl.width = Math.round(width * dpr);
    canvasEl.height = Math.round(height * dpr);
    drawFrame(0);
  }

  let resizeTimer = null;
  const resizeObserver = new ResizeObserver(() => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resize, 90);
  });
  resizeObserver.observe(canvasEl);

  const intersectionObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries.some((e) => e.isIntersecting);
      syncLoopState();
    },
    { threshold: 0.01 }
  );
  intersectionObserver.observe(canvasEl);

  document.addEventListener("visibilitychange", syncLoopState);
  reducedMotionQuery.addEventListener("change", () => {
    syncLoopState();
    drawFrame(0);
  });

  function shouldRunLoop() {
    if (document.hidden || !isVisible) return false;
    if (mode === "idle" || mode === "drag" || mode === "uploading" || mode === "error") return false;
    if (isReducedMotion()) return false;
    return true;
  }

  function syncLoopState() {
    const want = shouldRunLoop();
    if (want && !isLoopActive) {
      isLoopActive = true;
      motion.addTick(onTick);
    } else if (!want && isLoopActive) {
      isLoopActive = false;
      motion.removeTick(onTick);
      drawFrame(0);
    }
  }

  function buildRibbonsFromPills(pills, animateStyle) {
    const reduced = isReducedMotion();
    const existingByGenre = new Map(ribbons.map((r) => [r.genre, r]));
    const nextRibbons = [];

    clipWeightsByGenre = new Map();
    targetWeightsByGenre = new Map();

    const activeEntries = pills.slice(0, 4);
    const usedRgbKeys = new Set();

    activeEntries.forEach((pill, rank) => {
      const style = getGenreStyle(pill.genre);
      let rgb = style.rgb || FALLBACK_RIBBON_RGBS[rank % FALLBACK_RIBBON_RGBS.length];
      if (pill.genre === "Other") {
        rgb = [59, 130, 246];
      }
      const key = rgb.join(",");
      if (usedRgbKeys.has(key)) {
        for (const candidate of FALLBACK_RIBBON_RGBS) {
          if (!usedRgbKeys.has(candidate.join(","))) {
            rgb = candidate;
            break;
          }
        }
      }
      usedRgbKeys.add(rgb.join(","));

      clipWeightsByGenre.set(pill.genre, pill.weight);
      targetWeightsByGenre.set(pill.genre, pill.weight);

      const bandKeys = ["bass", "lowMid", "highMid", "treble"];
      const prev = existingByGenre.get(pill.genre);
      if (prev && animateStyle === "morph") {
        prev.rank = rank;
        prev.rgb = rgb;
        prev.targetWeight = pill.weight;
        prev.leaving = false;
        motion.tween(prev, {
          currentWeight: pill.weight,
          enterScale: 1,
          opacity: 1,
          duration: reduced ? 0.15 : 0.65,
          ease: "power2.out",
          onUpdate: reduced ? () => drawFrame(0) : undefined,
        });
        nextRibbons.push(prev);
      } else {
        const rib = {
          genre: pill.genre,
          rgb,
          rank,
          bandKey: bandKeys[rank % bandKeys.length],
          // Pure smooth helical harmonics (zero jagged kinks)
          freq: 1.35 + rank * 0.26,
          zFreq: 1.25 + rank * 0.24,
          phase: rank * 1.55,
          twistTurns: 1.35 + rank * 0.28,
          targetWeight: pill.weight,
          currentWeight: pill.weight,
          enterScale: reduced ? 1 : 0,
          opacity: reduced ? 1 : 0,
          leaving: false,
        };
        if (!reduced) {
          motion.tween(rib, {
            enterScale: 1,
            opacity: 1,
            duration: animateStyle === "morph" ? 0.65 : 0.9,
            delay: animateStyle === "enter" ? rank * 0.1 : 0,
            ease: "power3.out",
          });
        }
        nextRibbons.push(rib);
      }
    });

    while (nextRibbons.length < 3) {
      const idx = nextRibbons.length;
      const rgb = FALLBACK_RIBBON_RGBS[idx % FALLBACK_RIBBON_RGBS.length];
      nextRibbons.push({
        genre: `_harmonic_${idx}`,
        rgb,
        rank: idx,
        bandKey: ["bass", "lowMid", "highMid", "treble"][idx % 4],
        freq: 1.45 + idx * 0.25,
        zFreq: 1.3 + idx * 0.22,
        phase: idx * 1.65,
        twistTurns: 1.4 + idx * 0.25,
        targetWeight: 0.22,
        currentWeight: 0.22,
        enterScale: 1,
        opacity: 0.85,
        leaving: false,
      });
    }

    ribbons = nextRibbons;
  }

  function setIdle() {
    mode = "idle";
    ribbons = [];
    syncLoopState();
    drawFrame(0);
  }

  function setDragOver(active) {
    if (active && mode === "idle") {
      mode = "drag";
      drawFrame(0);
    } else if (!active && mode === "drag") {
      mode = "idle";
      drawFrame(0);
    }
  }

  function setUploading() {
    mode = "uploading";
    syncLoopState();
    drawFrame(0);
  }

  function setScanning() {
    mode = "scanning";
    anim.scanPhase = 0;
    anim.flattenScale = 1;
    syncLoopState();
    drawFrame(0);
  }

  function setError() {
    const reduced = isReducedMotion();
    if (mode === "resolved" || mode === "degraded") {
      motion.tween(anim, {
        flattenScale: 0,
        duration: reduced ? 0.15 : 0.3,
        ease: "power2.out",
        onUpdate: () => drawFrame(0),
        onComplete: () => {
          mode = "error";
          ribbons = [];
          syncLoopState();
          drawFrame(0);
        },
      });
    } else {
      mode = "error";
      ribbons = [];
      syncLoopState();
      drawFrame(0);
    }
  }

  function setResolved({ genreBlend, degraded = false, tempo = 120, brightness = 2000, transition = "enter" }) {
    tempoBpm = Number.isFinite(tempo) && tempo > 0 ? tempo : 120;
    brightnessHz = Number.isFinite(brightness) && brightness > 0 ? brightness : 2000;
    anim.flattenScale = 1;
    anim.velocityScale = playbackState === "playing" ? 1.0 : 0.28;

    if (degraded || !Array.isArray(genreBlend) || genreBlend.length === 0) {
      mode = "degraded";
      ribbons = [];
      syncLoopState();
      drawFrame(0);
      return;
    }

    const pills = buildGenrePillsData(genreBlend);
    mode = "resolved";
    buildRibbonsFromPills(pills, transition);
    syncLoopState();
    drawFrame(0);
  }

  function setPlaybackState(nextState) {
    playbackState = nextState;
    const reduced = isReducedMotion();
    if (nextState === "playing") {
      motion.tween(anim, {
        velocityScale: 1.0,
        duration: reduced ? 0.05 : 0.35,
        ease: "power2.out",
      });
      weightLerpTau = 0.28;
    } else {
      // Smoothly ease into subtle idle breathing motion instead of stopping dead
      motion.tween(anim, {
        velocityScale: 0.26,
        duration: reduced ? 0.05 : 0.55,
        ease: "power2.out",
      });
      targetWeightsByGenre = new Map(clipWeightsByGenre);
      weightLerpTau = 0.6;
    }
  }

  function setSegmentBlend(segment, instant = false) {
    if (mode !== "resolved") return;
    if (!segment || !Array.isArray(segment.blend) || segment.blend.length === 0) {
      targetWeightsByGenre = new Map(clipWeightsByGenre);
      return;
    }
    const segPills = buildGenrePillsData(segment.blend);
    const map = new Map();
    for (const p of segPills) {
      map.set(p.genre, p.weight);
    }
    targetWeightsByGenre = map;
    if (instant) {
      for (const r of ribbons) {
        if (map.has(r.genre)) r.currentWeight = map.get(r.genre);
      }
      drawFrame(0);
    }
  }

  function setProgress() {
    // No vertical white playhead line cutting through the 3D wave
  }

  function setAudioRms(normalizedRms) {
    audioBands.rms = Math.max(0, Math.min(1, Number(normalizedRms) || 0));
  }

  function setAudioBands(bands) {
    if (!bands) return;
    audioBands = bands;
  }

  function drawSubtleHorizon(color) {
    const midY = Math.round(height / 2) + 0.5;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(width * 0.06, midY);
    ctx.lineTo(width * 0.94, midY);
    ctx.stroke();
    ctx.restore();
  }

  function drawScanRibbons(dtSec) {
    if (!isReducedMotion()) {
      anim.scanPhase += dtSec * 2.1;
    }
    const cy = height * 0.5;
    const padX = width * 0.05;
    const spanX = width - padX * 2;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    for (let r = 0; r < 3; r += 1) {
      const alpha = r === 0 ? 0.55 : r === 1 ? 0.30 : 0.16;
      const grad = ctx.createLinearGradient(padX, cy, padX + spanX, cy);
      grad.addColorStop(0, "rgba(255, 255, 255, 0)");
      grad.addColorStop(0.2, `rgba(255, 255, 255, ${alpha})`);
      grad.addColorStop(0.8, `rgba(255, 255, 255, ${alpha})`);
      grad.addColorStop(1, "rgba(255, 255, 255, 0)");
      ctx.strokeStyle = grad;
      ctx.lineWidth = r === 0 ? 2.2 : 1.3;
      ctx.beginPath();
      for (let i = 0; i <= segCount; i += 1) {
        const u = i / segCount;
        const env = Math.pow(Math.sin(Math.PI * u), 2.1);
        const x = padX + u * spanX;
        const y =
          cy +
          Math.sin(2 * Math.PI * (1.7 + r * 0.45) * u - anim.scanPhase + r * 1.4) *
            height *
            (0.18 - r * 0.03) *
            env;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function evaluateSiriLobe(rib, u, ampY, t, bandEnergy) {
    // Smooth Siri-style Gaussian pinch to zero at both horizontal edges
    const env = Math.pow(Math.sin(Math.PI * u), 2.15);
    const speed = 0.78 + rib.rank * 0.16;
    const wave1 = Math.sin(Math.PI * (2.2 + rib.rank * 0.65) * u - t * speed + rib.phase);
    const wave2 = 0.48 * Math.sin(Math.PI * (3.6 + rib.rank * 0.55) * u + t * (speed * 0.62) + rib.phase * 1.35);
    const wave3 = 0.22 * Math.cos(Math.PI * (5.0 + rib.rank * 0.4) * u - t * 0.9 + rib.rank * 0.9);
    const energy = 1 + 0.48 * bandEnergy;
    // Always positive symmetric envelope height + subtle organic asymmetry
    const raw = Math.abs(wave1 + wave2 + wave3);
    const upper = (0.18 + 0.82 * raw) * ampY * env * energy;
    const lower = (0.14 + 0.72 * Math.abs(wave1 - wave2 * 0.65 + wave3 * 0.5)) * ampY * env * energy;
    return { upper, lower };
  }

  function drawLiquidLightWave(rib, cy, padX, spanX, maxAmpY, wMax, t, isPrimary, reduced) {
    const isPlaying = playbackState === "playing" && !reduced;
    const bandEnergy = isPlaying ? (audioBands[rib.bandKey] || audioBands.rms || 0) : 0;
    const idleBreathe = reduced ? 1 : 1 + 0.055 * Math.sin(anim.breatheClock * 0.85 + rib.rank * 1.2);
    const weightRatio = 0.54 + 0.46 * (rib.currentWeight / wMax);
    const ampY = maxAmpY * weightRatio * rib.enterScale * anim.flattenScale * idleBreathe;

    const topPts = new Array(segCount + 1);
    const botPts = new Array(segCount + 1);
    let minY = cy;
    let maxY = cy;

    for (let i = 0; i <= segCount; i += 1) {
      const u = i / segCount;
      const x = padX + u * spanX;
      const { upper, lower } = evaluateSiriLobe(rib, u, ampY, t, bandEnergy);
      const yTop = cy - upper;
      const yBot = cy + lower;
      if (yTop < minY) minY = yTop;
      if (yBot > maxY) maxY = yBot;
      topPts[i] = { x, y: yTop };
      botPts[i] = { x, y: yBot };
    }

    const [r, g, b] = rib.rgb;
    const aScale = rib.opacity;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";

    // 1. Translucent liquid-light body with natural additive bloom at wave overlaps
    const fillGrad = ctx.createLinearGradient(0, minY, 0, maxY);
    fillGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(0.08 * aScale).toFixed(3)})`);
    fillGrad.addColorStop(0.32, `rgba(${r}, ${g}, ${b}, ${(0.28 * aScale).toFixed(3)})`);
    fillGrad.addColorStop(0.5, `rgba(${Math.min(255, r + 40)}, ${Math.min(255, g + 40)}, ${Math.min(255, b + 40)}, ${(0.36 * aScale).toFixed(3)})`);
    fillGrad.addColorStop(0.68, `rgba(${r}, ${g}, ${b}, ${(0.24 * aScale).toFixed(3)})`);
    fillGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, ${(0.06 * aScale).toFixed(3)})`);

    ctx.fillStyle = fillGrad;
    ctx.beginPath();
    ctx.moveTo(topPts[0].x, cy);
    for (let i = 0; i <= segCount; i += 1) {
      ctx.lineTo(topPts[i].x, topPts[i].y);
    }
    for (let i = segCount; i >= 0; i -= 1) {
      ctx.lineTo(botPts[i].x, botPts[i].y);
    }
    ctx.closePath();
    ctx.fill();

    // 2. Soft luminous outer glow ribbon along upper & lower glass crests
    const glowGrad = ctx.createLinearGradient(padX, cy, padX + spanX, cy);
    glowGrad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 0)`);
    glowGrad.addColorStop(0.14, `rgba(${r}, ${g}, ${b}, ${((isPrimary ? 0.24 : 0.14) * aScale).toFixed(3)})`);
    glowGrad.addColorStop(0.86, `rgba(${r}, ${g}, ${b}, ${((isPrimary ? 0.24 : 0.14) * aScale).toFixed(3)})`);
    glowGrad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

    ctx.strokeStyle = glowGrad;
    ctx.lineWidth = isPrimary ? 8 : 5.5;
    ctx.beginPath();
    for (let i = 0; i <= segCount; i += 1) {
      if (i === 0) ctx.moveTo(topPts[i].x, topPts[i].y);
      else ctx.lineTo(topPts[i].x, topPts[i].y);
    }
    ctx.stroke();

    // 3. Crisp pearlescent silk rim on upper & subtle lower edge
    const lr = Math.min(255, r + (isPrimary ? 95 : 55));
    const lg = Math.min(255, g + (isPrimary ? 95 : 55));
    const lb = Math.min(255, b + (isPrimary ? 95 : 55));
    const rimGrad = ctx.createLinearGradient(padX, cy, padX + spanX, cy);
    rimGrad.addColorStop(0, `rgba(${lr}, ${lg}, ${lb}, 0)`);
    rimGrad.addColorStop(0.12, `rgba(${lr}, ${lg}, ${lb}, ${((isPrimary ? 0.85 : 0.58) * aScale).toFixed(3)})`);
    rimGrad.addColorStop(0.88, `rgba(${lr}, ${lg}, ${lb}, ${((isPrimary ? 0.85 : 0.58) * aScale).toFixed(3)})`);
    rimGrad.addColorStop(1, `rgba(${lr}, ${lg}, ${lb}, 0)`);

    ctx.strokeStyle = rimGrad;
    ctx.lineWidth = isPrimary ? 1.85 : 1.25;
    ctx.beginPath();
    for (let i = 0; i <= segCount; i += 1) {
      if (i === 0) ctx.moveTo(topPts[i].x, topPts[i].y);
      else ctx.lineTo(topPts[i].x, topPts[i].y);
    }
    ctx.stroke();

    ctx.lineWidth = isPrimary ? 1.2 : 0.9;
    ctx.globalAlpha = 0.65;
    ctx.beginPath();
    for (let i = 0; i <= segCount; i += 1) {
      if (i === 0) ctx.moveTo(botPts[i].x, botPts[i].y);
      else ctx.lineTo(botPts[i].x, botPts[i].y);
    }
    ctx.stroke();

    ctx.restore();
  }

  function drawCenterLightThread(cy, padX, spanX, t, reduced) {
    const isPlaying = playbackState === "playing" && !reduced;
    const midEnergy = isPlaying ? (audioBands.lowMid + audioBands.highMid) * 0.5 : 0;

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const grad = ctx.createLinearGradient(padX, cy, padX + spanX, cy);
    grad.addColorStop(0, "rgba(255, 255, 255, 0)");
    grad.addColorStop(0.16, "rgba(255, 255, 255, 0.34)");
    grad.addColorStop(0.5, "rgba(255, 255, 255, 0.58)");
    grad.addColorStop(0.84, "rgba(255, 255, 255, 0.34)");
    grad.addColorStop(1, "rgba(255, 255, 255, 0)");

    ctx.strokeStyle = grad;
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    for (let i = 0; i <= segCount; i += 1) {
      const u = i / segCount;
      const env = Math.pow(Math.sin(Math.PI * u), 1.8);
      const x = padX + u * spanX;
      const ripple = Math.sin(Math.PI * 3.5 * u - t * 1.6) * (3 + 14 * midEnergy) * env;
      if (i === 0) ctx.moveTo(x, cy + ripple);
      else ctx.lineTo(x, cy + ripple);
    }
    ctx.stroke();
    ctx.restore();
  }

  function draw3DVolumetricRibbons(dtSec, isNeutral = false) {
    const reduced = isReducedMotion();
    const tempoScale = Math.max(0.65, Math.min(1.55, tempoBpm / 120));

    if (!reduced) {
      anim.phaseClock += dtSec * 0.78 * tempoScale * anim.velocityScale;
      anim.breatheClock += dtSec * 0.95;
      const alphaLerp = dtSec > 0 ? 1 - Math.exp(-dtSec / Math.max(0.05, weightLerpTau)) : 0;
      for (const r of ribbons) {
        if (r.leaving) continue;
        const tgt = targetWeightsByGenre.has(r.genre)
          ? targetWeightsByGenre.get(r.genre)
          : r.targetWeight;
        r.currentWeight += (tgt - r.currentWeight) * alphaLerp;
      }
    }

    const activeRibbons = isNeutral
      ? [
          { rgb: [212, 224, 244], rank: 0, bandKey: "bass", freq: 1.4, phase: 0, currentWeight: 0.5, enterScale: 1, opacity: 0.85 },
          { rgb: [160, 182, 214], rank: 1, bandKey: "lowMid", freq: 1.7, phase: 2.1, currentWeight: 0.35, enterScale: 1, opacity: 0.68 },
          { rgb: [122, 144, 180], rank: 2, bandKey: "highMid", freq: 2.0, phase: 4.2, currentWeight: 0.25, enterScale: 1, opacity: 0.52 },
        ]
      : ribbons.filter((r) => r.opacity > 0.01);

    if (activeRibbons.length === 0) return;

    let wMax = 0.01;
    for (const r of activeRibbons) {
      if (r.currentWeight > wMax) wMax = r.currentWeight;
    }

    const cy = height * 0.5;
    const padX = width * 0.03;
    const spanX = width - padX * 2;
    const maxAmpY = height * 0.30;
    const t = anim.phaseClock;

    for (let idx = activeRibbons.length - 1; idx >= 0; idx -= 1) {
      drawLiquidLightWave(
        activeRibbons[idx],
        cy,
        padX,
        spanX,
        maxAmpY,
        wMax,
        t,
        idx === 0,
        reduced
      );
    }

    drawCenterLightThread(cy, padX, spanX, t, reduced);
  }

  function drawFrame(dtSec) {
    if (!ctx || width <= 0 || height <= 0) return;
    const t0 = performance.now();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.globalCompositeOperation = "source-over";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (mode === "idle" || mode === "uploading") {
      drawSubtleHorizon("rgba(255, 255, 255, 0.10)");
    } else if (mode === "drag") {
      drawSubtleHorizon("rgba(204, 255, 0, 0.45)");
    } else if (mode === "error") {
      drawSubtleHorizon("rgba(252, 165, 165, 0.35)");
    } else if (mode === "scanning") {
      drawScanRibbons(dtSec);
    } else if (mode === "degraded") {
      draw3DVolumetricRibbons(dtSec, true);
    } else if (mode === "resolved") {
      draw3DVolumetricRibbons(dtSec, false);
    }

    ctx.restore();

    const frameMs = performance.now() - t0;
    if (frameMs > 10 && segCount > 72) {
      slowFrameStreak += 1;
      if (slowFrameStreak >= 30) {
        segCount = 72;
      }
    } else {
      slowFrameStreak = 0;
    }
  }

  function onTick(_timeSec, dtSec) {
    drawFrame(dtSec);
  }

  resize();

  return {
    setIdle,
    setDragOver,
    setUploading,
    setScanning,
    setResolved,
    setError,
    setPlaybackState,
    setSegmentBlend,
    setProgress,
    setAudioRms,
    setAudioBands,
    resize,
    tween: motion.tween,
  };
}
