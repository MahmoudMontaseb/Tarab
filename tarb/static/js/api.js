/**
 * Localhost API client (§7.4, §13.1, §13.2).
 * All requests stay strictly relative to 127.0.0.1 origin.
 */

export const ERROR_COPY = Object.freeze({
  unsupported_type: "That file type isn't supported. Use MP3, WAV, FLAC or OGG.",
  file_too_large: "That file is over 15 MB. Trim it to a 30-second clip and try again.",
  audio_silent: "We couldn't hear anything in this clip. It looks silent.",
  decode_failed: "This file couldn't be decoded. It may be corrupted or DRM-protected.",
  server_busy: "Another analysis is running. Try again in a moment.",
  timeout: "Analysis took too long and was stopped.",
  network_down: "Can't reach the local Tarb server. Check that `python -m tarb serve` is running.",
});

export class ApiError extends Error {
  constructor(code, message, { status = 0, retryable = false, detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.retryable = retryable;
    this.detail = detail;
  }
}

function mapHttpError(status, payload) {
  const code = payload && typeof payload.error === "string" ? payload.error : "";
  const detail = payload && payload.detail ? payload.detail : null;

  if (status === 415 || code === "unsupported_type") {
    return new ApiError("unsupported_type", ERROR_COPY.unsupported_type, { status, retryable: false, detail });
  }
  if (status === 413 || code === "file_too_large") {
    return new ApiError("file_too_large", ERROR_COPY.file_too_large, { status, retryable: false, detail });
  }
  if (code === "audio_too_short") {
    const dur = detail && typeof detail.analyzed_duration_s === "number" ? detail.analyzed_duration_s : 0;
    const msg =
      (payload && payload.message) ||
      `This clip is ${dur.toFixed(1)} s long. Song DNA needs at least 5 seconds.`;
    return new ApiError("audio_too_short", msg, { status, retryable: false, detail });
  }
  if (code === "audio_silent") {
    return new ApiError("audio_silent", ERROR_COPY.audio_silent, { status, retryable: false, detail });
  }
  if (status === 422 || code === "decode_failed") {
    return new ApiError("decode_failed", (payload && payload.message) || ERROR_COPY.decode_failed, {
      status,
      retryable: false,
      detail,
    });
  }
  if (status === 409 || code === "server_busy") {
    return new ApiError("server_busy", ERROR_COPY.server_busy, { status, retryable: true, detail });
  }
  if (status === 0) {
    return new ApiError("network_down", ERROR_COPY.network_down, { status, retryable: true, detail });
  }
  return new ApiError(
    code || "request_failed",
    (payload && (payload.message || payload.error)) || `Request failed (HTTP ${status})`,
    {
      status,
      retryable: status === 408 || status === 503 || status === 504,
      detail,
    }
  );
}

async function fetchJson(url, options = {}) {
  let resp;
  try {
    resp = await fetch(url, options);
  } catch {
    throw new ApiError("network_down", ERROR_COPY.network_down, { status: 0, retryable: true });
  }
  let payload = null;
  try {
    payload = await resp.json();
  } catch {
    payload = null;
  }
  if (!resp.ok) {
    throw mapHttpError(resp.status, payload);
  }
  return payload;
}

export function fetchCatalog({ genre = "", q = "", limit = 200 } = {}) {
  const params = new URLSearchParams();
  if (genre) params.set("genre", genre);
  if (q) params.set("q", q);
  params.set("limit", String(limit));
  return fetchJson(`/api/catalog?${params.toString()}`);
}

export function queryTrack({ trackId, mode = "audio", k = 10, excludeSameArtist = false, includeDna = true }) {
  const params = new URLSearchParams({
    track_id: String(trackId),
    mode,
    k: String(k),
    exclude_same_artist: excludeSameArtist ? "1" : "0",
  });
  if (includeDna) {
    params.set("include", "dna");
  }
  return fetchJson(`/api/query?${params.toString()}`);
}

export function requeryCachedUpload({ sha256, filename, mode = "audio", k = 10 }) {
  const params = new URLSearchParams({
    sha256,
    filename: filename || "clip.mp3",
    mode,
    k: String(k),
  });
  return fetchJson(`/api/analyze?${params.toString()}`);
}

export function inferAudioMime(file) {
  const ext = (file.name || "").toLowerCase().split(".").pop();
  const byExt = {
    mp3: "audio/mpeg",
    wav: "audio/wav",
    flac: "audio/flac",
    ogg: "audio/ogg",
  };
  if (ext && byExt[ext]) return byExt[ext];
  if (file.type && file.type.startsWith("audio/")) return file.type;
  return "application/octet-stream";
}

/**
 * Upload raw audio via XMLHttpRequest for upload progress (§7.1, §13.1).
 * Returns `{ promise, abort }`.
 */
export function uploadClipForAnalysis(file, { mode = "audio", k = 10, onProgress, onUploadComplete } = {}) {
  const xhr = new XMLHttpRequest();
  let aborted = false;

  const promise = new Promise((resolve, reject) => {
    const params = new URLSearchParams({ mode, k: String(k) });
    xhr.open("POST", `/api/analyze?${params.toString()}`, true);
    xhr.timeout = 30000;
    xhr.setRequestHeader("Content-Type", inferAudioMime(file));
    xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name || "clip.mp3"));

    xhr.upload.addEventListener("progress", (ev) => {
      if (ev.lengthComputable && typeof onProgress === "function") {
        const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
        onProgress(pct);
      }
    });

    xhr.upload.addEventListener("load", () => {
      if (typeof onUploadComplete === "function") {
        onUploadComplete();
      }
    });

    xhr.addEventListener("load", () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && payload) {
        resolve(payload);
      } else {
        reject(mapHttpError(xhr.status, payload));
      }
    });

    xhr.addEventListener("timeout", () => {
      reject(new ApiError("timeout", ERROR_COPY.timeout, { status: 0, retryable: true }));
    });

    xhr.addEventListener("error", () => {
      reject(new ApiError("network_down", ERROR_COPY.network_down, { status: 0, retryable: true }));
    });

    xhr.addEventListener("abort", () => {
      reject(new ApiError("aborted", "Upload cancelled.", { status: 0, retryable: false }));
    });

    xhr.send(file);
  });

  return {
    promise,
    abort() {
      if (!aborted) {
        aborted = true;
        xhr.abort();
      }
    },
  };
}

export function fetchCachedLyrics({ trackId = null, sha256 = null, lang = "en" }) {
  const params = new URLSearchParams({ lang });
  if (sha256) {
    params.set("sha256", String(sha256));
  } else {
    params.set("track_id", String(trackId));
  }
  return fetchJson(`/api/lyrics?${params.toString()}`);
}

export function generateTrackLyrics({ trackId = null, sha256 = null, lang = "en", regenerate = false }) {
  const body = sha256
    ? { sha256: String(sha256), lang, regenerate }
    : { track_id: Number(trackId), lang, regenerate };
  return fetchJson("/api/generate_lyrics", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
