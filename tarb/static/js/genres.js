/**
 * Genre color registry, largest-remainder rounding, match %, time formatting,
 * borderless editorial dot legend, and geometric waveform DNA chip.
 */

export const GENRE_REGISTRY = Object.freeze({
  Tarab: { color: "#F59E0B", rgb: [245, 158, 11], name: "Warm Gold", dash: [] },
  International: { color: "#F59E0B", rgb: [245, 158, 11], name: "Warm Gold", dash: [6, 3] },
  Pop: { color: "#FF2E55", rgb: [255, 46, 85], name: "Crimson", dash: [] },
  Electronic: { color: "#CCFF00", rgb: [204, 255, 0], name: "Acid Lime", dash: [] },
  "Hip-Hop": { color: "#3B82F6", rgb: [59, 130, 246], name: "Electric Blue", dash: [] },
  Folk: { color: "#10B981", rgb: [16, 185, 129], name: "Emerald", dash: [] },
  Rock: { color: "#FDE047", rgb: [253, 224, 71], name: "Lemon", dash: [6, 3] },
  Instrumental: { color: "#38BDF8", rgb: [56, 189, 248], name: "Azure", dash: [1.5, 3] },
  Experimental: { color: "#F472B6", rgb: [244, 114, 182], name: "Flamingo", dash: [1.5, 3] },
  Other: { color: "#686876", rgb: [104, 104, 118], name: "Graphite", dash: [1.5, 3] },
});

const warnedUnknownGenres = new Set();

export function getGenreStyle(genreKey) {
  if (genreKey && Object.prototype.hasOwnProperty.call(GENRE_REGISTRY, genreKey)) {
    return GENRE_REGISTRY[genreKey];
  }
  if (genreKey && !warnedUnknownGenres.has(genreKey)) {
    warnedUnknownGenres.add(genreKey);
    console.warn(`[Tarb] Unknown genre class "${genreKey}" — falling back to Other styling.`);
  }
  return GENRE_REGISTRY.Other;
}

/**
 * Largest-remainder rounding:
 * Up to 3 named genres with p >= 5%, plus Other N% when remainder > 0.
 * Always sums to 100. Ordered descending by p, ties alphabetical.
 */
export function buildGenrePillsData(rawBlend) {
  if (!Array.isArray(rawBlend) || rawBlend.length === 0) {
    return [];
  }

  const normalized = rawBlend
    .filter((item) => item && typeof item.p === "number" && Number.isFinite(item.p) && item.p > 0)
    .map((item) => ({ genre: String(item.genre), p: item.p }));

  const totalP = normalized.reduce((acc, item) => acc + item.p, 0);
  if (totalP <= 0) return [];

  const sorted = normalized
    .map((item) => ({ genre: item.genre, p: item.p / totalP }))
    .sort((a, b) => (b.p !== a.p ? b.p - a.p : a.genre.localeCompare(b.genre)));

  const topNamed = sorted.filter((item) => item.p >= 0.05 && item.genre !== "Other").slice(0, 3);
  if (topNamed.length === 0 && sorted.length > 0) {
    topNamed.push(sorted[0]);
  }

  const topSum = topNamed.reduce((acc, item) => acc + item.p, 0);
  const remainderP = Math.max(0, 1 - topSum);

  const buckets = topNamed.map((item) => ({ genre: item.genre, rawPct: item.p * 100, isOther: false }));
  if (remainderP > 1e-6) {
    buckets.push({ genre: "Other", rawPct: remainderP * 100, isOther: true });
  }

  const floored = buckets.map((b, idx) => ({
    ...b,
    idx,
    pct: Math.floor(b.rawPct),
    frac: b.rawPct - Math.floor(b.rawPct),
  }));

  let remaining = 100 - floored.reduce((acc, b) => acc + b.pct, 0);
  const byFrac = [...floored].sort((a, b) => {
    if (b.frac !== a.frac) return b.frac - a.frac;
    if (a.isOther !== b.isOther) return a.isOther ? 1 : -1;
    return a.genre.localeCompare(b.genre);
  });

  for (let i = 0; i < remaining && i < byFrac.length; i += 1) {
    byFrac[i].pct += 1;
  }

  const namedOut = floored
    .filter((b) => !b.isOther && b.pct > 0)
    .sort((a, b) => (b.pct !== a.pct ? b.pct - a.pct : a.genre.localeCompare(b.genre)));

  const otherBucket = floored.find((b) => b.isOther && b.pct > 0);
  if (otherBucket) {
    namedOut.push(otherBucket);
  }

  return namedOut.map((b) => ({
    genre: b.genre,
    pct: b.pct,
    weight: b.pct / 100,
    style: getGenreStyle(b.genre),
  }));
}

function createGenreRatioBadge(item) {
  const row = document.createElement("span");
  row.className = "genre-inline-item";
  row.tabIndex = 0;
  row.setAttribute("aria-label", `${item.genre}: ${item.pct}%`);
  row.style.setProperty("--genre-swatch", item.style.color);

  const dot = document.createElement("span");
  dot.className = "genre-dot";
  dot.style.backgroundColor = item.style.color;
  dot.setAttribute("aria-hidden", "true");

  const pctSpan = document.createElement("span");
  pctSpan.className = "genre-inline-pct genre-pill-pct";
  pctSpan.dataset.targetPct = String(item.pct);
  pctSpan.textContent = `${item.pct}%`;

  const tip = document.createElement("span");
  tip.className = "genre-hover-tip";
  tip.setAttribute("role", "tooltip");

  const tipDot = document.createElement("span");
  tipDot.className = "genre-hover-tip-dot";
  tipDot.style.backgroundColor = item.style.color;
  tipDot.setAttribute("aria-hidden", "true");

  const tipName = document.createElement("span");
  tipName.className = "genre-hover-tip-name";
  tipName.textContent = item.genre;

  const tipPct = document.createElement("span");
  tipPct.className = "genre-hover-tip-pct mono";
  tipPct.textContent = `${item.pct}%`;

  tip.append(tipDot, tipName, tipPct);
  row.append(dot, pctSpan, tip);
  return row;
}

/**
 * Color-only genre ratio badges (dot + percentage, no genre text label).
 * Hovering or focusing reveals a tooltip identifying the genre.
 */
export function renderGenrePills(containerEl, rawBlend, isDegraded = false) {
  containerEl.textContent = "";
  if (isDegraded || !Array.isArray(rawBlend) || rawBlend.length === 0) {
    const note = document.createElement("span");
    note.className = "degraded-note";
    note.textContent = "Genre blend unavailable. Matches use raw audio similarity.";
    containerEl.appendChild(note);
    return [];
  }

  const pills = buildGenrePillsData(rawBlend);
  for (const item of pills) {
    containerEl.appendChild(createGenreRatioBadge(item));
  }
  return pills;
}

export function formatBlendAriaLabel(pills) {
  if (!pills || pills.length === 0) {
    return "Song DNA: neutral audio waveform, genre model unavailable";
  }
  const parts = pills.map((p) => `${p.pct} percent ${p.genre}`);
  return `Song DNA: ${parts.join(", ")}`;
}

export function formatTime(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "0:00";
  }
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${secs < 10 ? "0" : ""}${secs}`;
}

export function computeMatchPercent(cosineSimilarity) {
  const clamped = Math.max(-1, Math.min(1, Number(cosineSimilarity) || 0));
  const angularPct = (1 - Math.acos(clamped) / Math.PI) * 100;
  return Math.round(angularPct * 10) / 10;
}

export function formatMatchTooltipMetric(cosineSimilarity) {
  const clamped = Math.max(-1, Math.min(1, Number(cosineSimilarity) || 0));
  const angleDeg = (Math.acos(clamped) * 180) / Math.PI;
  const angularPct = ((1 - Math.acos(clamped) / Math.PI) * 100).toFixed(1);
  return `Angular ${angularPct}% · Cosine ${clamped.toFixed(3)} · Angle ${angleDeg.toFixed(1)}°`;
}

export function formatNumberWithCommas(val) {
  const num = Number(val);
  if (!Number.isFinite(num)) return "—";
  return Math.round(num).toLocaleString("en-US");
}

/**
 * Condense verbose FMA Creative Commons strings into crisp standard badges
 * (e.g. "Attribution-NonCommercial-ShareAlike 3.0 International" -> "CC BY-NC-SA 3.0")
 * while callers preserve the verbatim legal string in `title`.
 */
export function formatLicenseShort(rawLicense) {
  const raw = String(rawLicense || "").trim();
  if (!raw) return "FMA CC";
  if (raw.startsWith("Local file")) return "Local clip";
  const lower = raw.toLowerCase();
  if (lower.includes("cc0")) return "CC0 1.0";
  if (lower.includes("public domain")) return "Public Domain";
  if (lower.includes("art libre")) return "Art Libre";
  if (lower.includes("sampling")) return "CC Sampling+";

  const parts = [];
  if (lower.includes("attribution") || lower.includes("music sharing")) parts.push("BY");
  if (lower.includes("noncommercial") || lower.includes("non-commercial")) parts.push("NC");
  if (lower.includes("sharealike") || lower.includes("share alike")) parts.push("SA");
  if (
    lower.includes("noderiv") ||
    lower.includes("no derivative") ||
    lower.includes("music sharing")
  ) {
    if (!parts.includes("ND")) parts.push("ND");
  }
  if (parts.length === 0) {
    return raw.length > 18 ? `${raw.slice(0, 16)}…` : raw;
  }
  const verMatch = raw.match(/\b([1-4]\.\d)\b/);
  const ver = verMatch ? ` ${verMatch[1]}` : "";
  return `CC ${parts.join("-")}${ver}`;
}

/**
 * Generated geometric multi-bar waveform DNA chip (no stock photography).
 */
const chipCache = new Map();

function hashSeed(key) {
  const str = String(key || "tarb");
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

export function getDnaChipCanvas(cacheKey, genreBlend, fallbackGenre = null, size = 44) {
  const key = `${size}:${cacheKey}:${(genreBlend || []).map((g) => g.genre).join(",")}:${fallbackGenre || ""}`;
  if (chipCache.has(key)) {
    return chipCache.get(key);
  }

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const off = document.createElement("canvas");
  off.width = size * dpr;
  off.height = size * dpr;
  const ctx = off.getContext("2d");
  if (!ctx) return off;

  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#16161E";
  ctx.fillRect(0, 0, size, size);

  const seed = hashSeed(cacheKey);
  const palette = [];
  if (Array.isArray(genreBlend) && genreBlend.length > 0) {
    for (const g of genreBlend.slice(0, 4)) {
      palette.push(getGenreStyle(g.genre).color);
    }
  } else if (fallbackGenre) {
    palette.push(getGenreStyle(fallbackGenre).color, "#CCFF00", "#FF2E55", "#3B82F6");
  } else {
    palette.push("#F59E0B", "#FF2E55", "#CCFF00", "#3B82F6");
  }

  const barCount = 9;
  const padX = size * 0.16;
  const usableW = size - padX * 2;
  const step = usableW / (barCount - 1);
  const barW = Math.max(2, size * 0.055);
  const midY = size / 2;

  for (let i = 0; i < barCount; i += 1) {
    const u = i / (barCount - 1);
    const bell = Math.sin(Math.PI * u);
    const jitter = 0.45 + 0.55 * (((seed >> (i % 16)) & 7) / 7);
    const h = Math.max(4, size * 0.62 * (0.28 + 0.72 * bell) * jitter);
    const x = padX + i * step - barW / 2;
    const y = midY - h / 2;
    ctx.fillStyle = palette[i % palette.length];
    ctx.beginPath();
    ctx.roundRect(x, y, barW, h, barW / 2);
    ctx.fill();
  }

  if (chipCache.size > 120) {
    const firstKey = chipCache.keys().next().value;
    chipCache.delete(firstKey);
  }
  chipCache.set(key, off);
  return off;
}

export function paintDnaChip(targetCanvas, cacheKey, genreBlend, fallbackGenre = null) {
  if (!targetCanvas) return;
  const size = targetCanvas.classList.contains("dna-chip-sm") ? 32 : 44;
  const src = getDnaChipCanvas(cacheKey, genreBlend, fallbackGenre, size);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (targetCanvas.width !== size * dpr || targetCanvas.height !== size * dpr) {
    targetCanvas.width = size * dpr;
    targetCanvas.height = size * dpr;
  }
  const ctx = targetCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, targetCanvas.width, targetCanvas.height);
  ctx.drawImage(src, 0, 0);
}

/**
 * Enable smooth ping-pong marquee ONLY when a title/artist overflows its container.
 * Leaves short strings completely static.
 */
export function syncMarqueeViewport(viewportEl) {
  if (!viewportEl) return;
  const track = viewportEl.querySelector(".marquee-track");
  if (!track) return;
  viewportEl.classList.remove("is-overflowing");
  viewportEl.style.removeProperty("--marquee-dist");
  viewportEl.style.removeProperty("--marquee-dur");
  const overflow = Math.ceil(track.scrollWidth - viewportEl.clientWidth);
  if (overflow > 3) {
    const dist = overflow + 16;
    const dur = Math.max(5.5, Math.min(18, dist / 24 + 3.2));
    viewportEl.style.setProperty("--marquee-dist", `${dist}px`);
    viewportEl.style.setProperty("--marquee-dur", `${dur.toFixed(1)}s`);
    viewportEl.classList.add("is-overflowing");
  }
}
