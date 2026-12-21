/**
 * Dynamic Fluid Wave Canvas Background (ported from HeroWave to 100% offline Canvas 2D)
 * - Fast 1024-entry trig lookup tables + 4-step interference wave shader
 * - Offscreen low-res buffer with smooth bilinear upscale for velvety fluid look at low CPU
 * - Smoothly morphs wave colors to match the currently playing song's genre theme
 * - Honors document visibility and prefers-reduced-motion
 */

const TABLE_SIZE = 1024;
const TABLE_MASK = TABLE_SIZE - 1;
const TWO_PI = Math.PI * 2;
const SIN_TABLE = new Float32Array(TABLE_SIZE);
const COS_TABLE = new Float32Array(TABLE_SIZE);

for (let i = 0; i < TABLE_SIZE; i += 1) {
  const angle = (i / TABLE_SIZE) * TWO_PI;
  SIN_TABLE[i] = Math.sin(angle);
  COS_TABLE[i] = Math.cos(angle);
}

function lookupTrig(table, x) {
  let wrapped = x % TWO_PI;
  if (wrapped < 0) wrapped += TWO_PI;
  const index = Math.floor((wrapped / TWO_PI) * TABLE_SIZE) & TABLE_MASK;
  return table[index];
}

function fastSin(x) {
  return lookupTrig(SIN_TABLE, x);
}

function fastCos(x) {
  return lookupTrig(COS_TABLE, x);
}

// Each theme provides [baseRGB, accentARgb, accentBRgb] in muted, eye-friendly studio 0..1 space
const GENRE_WAVE_PALETTES = Object.freeze({
  default: {
    base: [0.05, 0.06, 0.09],
    accentA: [0.20, 0.30, 0.48],
    accentB: [0.36, 0.18, 0.22],
  },
  rock: {
    base: [0.07, 0.04, 0.05],
    accentA: [0.46, 0.16, 0.19],
    accentB: [0.44, 0.26, 0.12],
  },
  "hip-hop": {
    base: [0.06, 0.05, 0.04],
    accentA: [0.46, 0.35, 0.14],
    accentB: [0.40, 0.18, 0.12],
  },
  electronic: {
    base: [0.04, 0.06, 0.11],
    accentA: [0.12, 0.38, 0.48],
    accentB: [0.24, 0.42, 0.22],
  },
  pop: {
    base: [0.07, 0.04, 0.09],
    accentA: [0.46, 0.18, 0.34],
    accentB: [0.44, 0.28, 0.16],
  },
  folk: {
    base: [0.04, 0.07, 0.05],
    accentA: [0.16, 0.38, 0.26],
    accentB: [0.40, 0.22, 0.16],
  },
  international: {
    base: [0.07, 0.05, 0.04],
    accentA: [0.46, 0.32, 0.14],
    accentB: [0.40, 0.20, 0.12],
  },
  tarab: {
    base: [0.07, 0.05, 0.04],
    accentA: [0.46, 0.32, 0.14],
    accentB: [0.40, 0.20, 0.12],
  },
  instrumental: {
    base: [0.04, 0.06, 0.10],
    accentA: [0.16, 0.34, 0.48],
    accentB: [0.38, 0.32, 0.18],
  },
  experimental: {
    base: [0.06, 0.04, 0.09],
    accentA: [0.42, 0.18, 0.34],
    accentB: [0.26, 0.40, 0.18],
  },
});

function clonePalette(p) {
  return {
    base: [...p.base],
    accentA: [...p.accentA],
    accentB: [...p.accentB],
  };
}

function lerpTriplet(cur, target, alpha) {
  cur[0] += (target[0] - cur[0]) * alpha;
  cur[1] += (target[1] - cur[1]) * alpha;
  cur[2] += (target[2] - cur[2]) * alpha;
}

export function createBgWave(canvasEl) {
  if (!canvasEl) {
    return { setTheme() {}, destroy() {} };
  }

  const ctx = canvasEl.getContext("2d", { alpha: false });
  if (!ctx) {
    return { setTheme() {}, destroy() {} };
  }

  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d");
  if (!offCtx) {
    return { setTheme() {}, destroy() {} };
  }
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  const SCALE = 5;
  const MAX_BUF_W = 320;
  const MAX_BUF_H = 200;

  let width = 160;
  let height = 100;
  let imageData = null;
  let data = null;
  let rafId = null;
  let lastFrameMs = performance.now();
  const startTime = performance.now();

  let targetPalette = GENRE_WAVE_PALETTES.default;
  const currentPalette = clonePalette(GENRE_WAVE_PALETTES.default);

  function resizeCanvas() {
    const cssW = Math.max(1, window.innerWidth);
    const cssH = Math.max(1, window.innerHeight);
    canvasEl.width = cssW;
    canvasEl.height = cssH;

    width = Math.max(64, Math.min(MAX_BUF_W, Math.floor(cssW / SCALE)));
    height = Math.max(48, Math.min(MAX_BUF_H, Math.floor(cssH / SCALE)));
    offCanvas.width = width;
    offCanvas.height = height;
    imageData = offCtx.createImageData(width, height);
    data = imageData.data;

    renderFrame(performance.now());
  }

  function renderFrame(nowMs) {
    if (!imageData || !data) return;

    const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
    lastFrameMs = nowMs;

    const lerpAlpha = 1 - Math.exp(-dtSec / 0.55);
    lerpTriplet(currentPalette.base, targetPalette.base, lerpAlpha);
    lerpTriplet(currentPalette.accentA, targetPalette.accentA, lerpAlpha);
    lerpTriplet(currentPalette.accentB, targetPalette.accentB, lerpAlpha);

    const time = (nowMs - startTime) * 0.001;
    const invH = 1 / height;
    const base = currentPalette.base;
    const accA = currentPalette.accentA;
    const accB = currentPalette.accentB;

    for (let y = 0; y < height; y += 1) {
      const uY = (2 * y - height) * invH;
      const rowOffset = y * width * 4;
      for (let x = 0; x < width; x += 1) {
        const uX = (2 * x - width) * invH;

        let a = 0;
        let d = 0;
        for (let i = 0; i < 4; i += 1) {
          a += fastCos(i - d + time * 0.26 - a * uX);
          d += fastSin(i * uY + a);
        }

        const wave = (fastSin(a) + fastCos(d)) * 0.5;
        const intensity = 0.24 + 0.26 * wave;
        const drift = 0.86 + 0.34 * fastCos(uX + uY + time * 0.18);
        const wA = Math.max(0, 0.42 * fastSin(a * 1.35 + time * 0.14) + 0.18);
        const wB = Math.max(0, 0.36 * fastCos(d * 1.75 + time * 0.10) + 0.14);

        const r = Math.min(0.46, (base[0] * drift + accA[0] * wA + accB[0] * wB) * intensity);
        const g = Math.min(0.46, (base[1] * drift + accA[1] * wA + accB[1] * wB) * intensity);
        const b = Math.min(0.48, (base[2] * drift + accA[2] * wA + accB[2] * wB) * intensity);

        const idx = rowOffset + x * 4;
        data[idx] = r * 255;
        data[idx + 1] = g * 255;
        data[idx + 2] = b * 255;
        data[idx + 3] = 255;
      }
    }

    offCtx.putImageData(imageData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(offCanvas, 0, 0, width, height, 0, 0, canvasEl.width, canvasEl.height);
  }

  function tick(nowMs) {
    rafId = null;
    if (document.hidden || reducedMotionQuery.matches) return;
    renderFrame(nowMs);
    rafId = window.requestAnimationFrame(tick);
  }

  function syncLoop() {
    if (document.hidden || reducedMotionQuery.matches) {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (reducedMotionQuery.matches) {
        renderFrame(performance.now());
      }
      return;
    }
    if (rafId === null) {
      lastFrameMs = performance.now();
      rafId = window.requestAnimationFrame(tick);
    }
  }

  function setTheme(themeKey) {
    const key = String(themeKey || "").trim().toLowerCase();
    targetPalette =
      (key && Object.prototype.hasOwnProperty.call(GENRE_WAVE_PALETTES, key)
        ? GENRE_WAVE_PALETTES[key]
        : GENRE_WAVE_PALETTES.default);
    if (reducedMotionQuery.matches) {
      Object.assign(currentPalette, clonePalette(targetPalette));
      renderFrame(performance.now());
    }
  }

  let resizeTimer = null;
  function onResize() {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resizeCanvas, 80);
  }

  window.addEventListener("resize", onResize);
  document.addEventListener("visibilitychange", syncLoop);
  reducedMotionQuery.addEventListener("change", syncLoop);

  resizeCanvas();
  syncLoop();

  return {
    setTheme,
    destroy() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (resizeTimer) clearTimeout(resizeTimer);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", syncLoop);
      reducedMotionQuery.removeEventListener("change", syncLoop);
    },
  };
}
