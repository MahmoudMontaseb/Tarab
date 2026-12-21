"""Offline localhost dashboard server (`127.0.0.1`) reusing TARB retrieval directly."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import soundfile as sf

from tarb.dataset import audio_path_for_track
from tarb.evaluation import build_fused_vectors, encode_genre_onehot
from tarb.features import (
    ExtractionSettings,
    compute_songdna_from_waveform,
    decode_audio_excerpt,
    extract_songdna,
)
from tarb.lyrics import (
    ALLOWED_LANGUAGES,
    GenerationBusyError,
    LyricsValidationError,
    OnDemandLyricsGenerator,
    extract_conditioning_values,
)
from tarb.mert_v3 import (
    MERTv3Embedder,
    V3_PROJECTION_FILENAME,
    load_v3_catalog_index,
)
from tarb.retrieval import (
    AudioPreprocessor,
    CosineKNNIndex,
    EnhancedAudioRetriever,
)
from tarb.schema import FEATURE_NAMES, SCHEMA_VERSION
from tarb.whisper_lyrics import (
    WhisperLyricsTranscriber,
    format_transcribed_record,
    probe_matches_language,
)

logger = logging.getLogger(__name__)
_AUDIO_STREAM_CHUNK_BYTES = 64 * 1024

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Seven documented SongDNA radar axes with explicit physical units.
RADAR_AXIS_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "energy",
        "label": "Energy",
        "unit": "RMS",
        "columns": ("rms_mean",),
        "description": "Mean time-domain frame RMS amplitude (linear full-scale).",
    },
    {
        "key": "tempo",
        "label": "Tempo",
        "unit": "BPM",
        "columns": ("tempo_bpm",),
        "description": "Estimated beat-tracked tempo in beats per minute.",
    },
    {
        "key": "brightness",
        "label": "Brightness",
        "unit": "Hz",
        "columns": ("spectral_centroid_mean",),
        "description": "Mean spectral centroid frequency (center of spectral mass).",
    },
    {
        "key": "rolloff",
        "label": "Rolloff",
        "unit": "Hz",
        "columns": ("spectral_rolloff_mean",),
        "description": "Mean 85% spectral energy rolloff frequency.",
    },
    {
        "key": "harmony",
        "label": "Harmony",
        "unit": "chroma",
        "columns": tuple(f"chroma_{i:02d}_mean" for i in range(12)),
        "description": "Mean STFT chroma energy across all 12 pitch classes.",
    },
    {
        "key": "contrast",
        "label": "Contrast",
        "unit": "dB",
        "columns": tuple(f"spectral_contrast_{i:02d}_mean" for i in range(7)),
        "description": "Mean peak-to-valley spectral contrast across 7 subbands.",
    },
    {
        "key": "zcr",
        "label": "ZCR",
        "unit": "rate",
        "columns": ("zcr_mean",),
        "description": "Mean time-domain zero-crossing rate per sample.",
    },
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_SAFE_JS_RE = re.compile(r"^[A-Za-z0-9._-]+\.js$")
_SAFE_WOFF2_RE = re.compile(r"^[A-Za-z0-9._-]+\.woff2$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_POST_BYTES = 4096
_MAX_UPLOAD_BYTES = 15 * 1024 * 1024
_UPLOAD_CACHE_MAX = 64
_SEGMENT_WINDOW_S = 5.0
_SEGMENT_HOP_S = 2.5

_ALLOWED_AUDIO_MIME_TO_SUFFIX: dict[str, str] = {
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
}
_ALLOWED_AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac", ".ogg"})

_FEATURE_INDEX_BY_NAME: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
_RADAR_AXIS_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(_FEATURE_INDEX_BY_NAME[col] for col in spec["columns"]) for spec in RADAR_AXIS_SPECS
)

_CSP_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "media-src 'self' blob:; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
)


def _compute_raw_radar_matrix(features_df: pd.DataFrame) -> np.ndarray:
    cols = []
    for axis in RADAR_AXIS_SPECS:
        axis_cols = list(axis["columns"])
        vals = features_df[axis_cols].to_numpy(dtype=np.float64).mean(axis=1)
        cols.append(vals)
    return np.column_stack(cols)


def _compute_raw_radar_vector(features: Sequence[float]) -> list[float]:
    arr = np.asarray(features, dtype=np.float64)
    return [float(arr[list(indices)].mean()) for indices in _RADAR_AXIS_INDICES]


def _format_genre_blend(genre_order: Sequence[str], probs: np.ndarray) -> list[dict[str, Any]]:
    pairs = [(str(genre), float(prob)) for genre, prob in zip(genre_order, probs, strict=True)]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return [{"genre": genre, "p": prob} for genre, prob in pairs]


def _probe_source_duration_s(audio_path: Path, fallback_s: float) -> float:
    try:
        info = sf.info(str(audio_path))
        if info.duration and info.duration > 0:
            return float(info.duration)
    except (sf.LibsndfileError, OSError, RuntimeError):
        pass
    return float(fallback_s)


def _compute_windowed_segments(
    y: np.ndarray,
    settings: ExtractionSettings,
    v2_retriever: EnhancedAudioRetriever | None,
    fallback_blend: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if v2_retriever is None or not v2_retriever.has_classifier:
        return []
    genre_order = getattr(v2_retriever, "genre_order_", ())
    if not genre_order:
        return []

    sr = settings.sample_rate
    total_samples = int(y.shape[0])
    dur_s = total_samples / float(sr) if sr > 0 else 0.0
    if dur_s <= 0.0:
        return []

    if dur_s < _SEGMENT_WINDOW_S:
        return [{"start_s": 0.0, "end_s": round(dur_s, 2), "blend": list(fallback_blend)}]

    windows: list[tuple[float, float]] = []
    start_s = 0.0
    while start_s + _SEGMENT_WINDOW_S <= dur_s + 1e-6:
        end_s = min(start_s + _SEGMENT_WINDOW_S, dur_s)
        windows.append((start_s, end_s))
        start_s += _SEGMENT_HOP_S
    if windows and (dur_s - windows[-1][1]) > 0.5:
        windows.append((max(0.0, dur_s - _SEGMENT_WINDOW_S), dur_s))

    valid_indices: list[int] = []
    valid_vectors: list[tuple[float, ...]] = []
    for idx, (win_start, win_end) in enumerate(windows):
        i0 = int(round(win_start * sr))
        i1 = min(total_samples, int(round(win_end * sr)))
        y_win = y[i0:i1]
        if y_win.shape[0] < settings.n_fft:
            continue
        rms = float(np.sqrt(np.mean(np.square(y_win, dtype=np.float64))))
        if rms < settings.min_rms_threshold:
            continue
        try:
            vec = compute_songdna_from_waveform(y_win, settings)
        except (ValueError, RuntimeError):
            continue
        if np.all(np.isfinite(vec)):
            valid_indices.append(idx)
            valid_vectors.append(vec)

    blends_by_idx: dict[int, list[dict[str, Any]]] = {}
    if valid_vectors:
        probs_mat = v2_retriever.predict_genre_proba(np.asarray(valid_vectors, dtype=np.float64))
        for idx, probs in zip(valid_indices, probs_mat, strict=True):
            blends_by_idx[idx] = _format_genre_blend(genre_order, probs)

    segments: list[dict[str, Any]] = []
    for idx, (win_start, win_end) in enumerate(windows):
        segments.append(
            {
                "start_s": round(win_start, 2),
                "end_s": round(win_end, 2),
                "blend": blends_by_idx.get(idx, list(fallback_blend)),
            }
        )
    return segments


def _sanitize_upload_filename(raw_header: str | None, default_suffix: str) -> tuple[str, str | None]:
    if not raw_header:
        return f"upload{default_suffix}", None
    decoded = unquote(raw_header)
    cleaned = "".join(ch for ch in decoded if ord(ch) >= 32 and ch != "\x7f").strip()
    cleaned = cleaned.replace("\\", "/").split("/")[-1].strip()
    if not cleaned or cleaned in (".", ".."):
        return f"upload{default_suffix}", None
    if len(cleaned) > 120:
        stem = Path(cleaned).stem[:110]
        suffix = Path(cleaned).suffix[:10]
        cleaned = f"{stem}{suffix}"
    suffix = Path(cleaned).suffix.lower() or None
    return cleaned, suffix


@dataclass
class DashboardState:
    """In-memory catalog, shared retrieval indices, and isolated offline lyric generator."""

    audio_dir: Path
    genre_order: tuple[str, ...]
    fusion_weight: float
    track_ids: tuple[int, ...]
    meta_by_id: dict[int, dict[str, Any]]
    radar_raw_by_id: dict[int, list[float]]
    radar_bounds: list[dict[str, float]]
    conditioning_by_id: dict[int, dict[str, float]]
    audio_index: CosineKNNIndex
    fused_index: CosineKNNIndex
    scaler: AudioPreprocessor | None = None
    v2_retriever: EnhancedAudioRetriever | None = None
    cold_start_index: CosineKNNIndex | None = None
    v2_model_meta: dict[str, Any] | None = None
    v3_index: CosineKNNIndex | None = None
    v3_model_meta: dict[str, Any] | None = None
    v3_embedder: MERTv3Embedder | None = None
    genre_blend_by_id: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    lyrics_generator: OnDemandLyricsGenerator | None = None
    whisper_transcriber: WhisperLyricsTranscriber | None = None
    dna_cache_by_id: dict[int, dict[str, Any]] = field(default_factory=dict)
    upload_cache: OrderedDict[str, dict[str, Any]] = field(default_factory=OrderedDict)
    analyze_lock: threading.Lock = field(default_factory=threading.Lock)
    cache_lock: threading.Lock = field(default_factory=threading.Lock)
    in_flight_prewarm_ids: set[int] = field(default_factory=set)

    @property
    def v2_model_ready(self) -> bool:
        return self.cold_start_index is not None and self.v2_retriever is not None

    @property
    def v3_model_ready(self) -> bool:
        return self.v3_index is not None

    @property
    def v3_upload_ready(self) -> bool:
        return (
            self.v3_index is not None
            and self.v3_embedder is not None
            and self.v3_embedder.is_ready_offline
        )

    @property
    def whisper_ready(self) -> bool:
        return self.whisper_transcriber is not None and self.whisper_transcriber.is_ready

    @property
    def lyrics_ready(self) -> bool:
        return bool(
            (self.lyrics_generator and self.lyrics_generator.is_ready) or self.whisper_ready
        )

    @property
    def lyrics_busy(self) -> bool:
        return bool(
            (self.lyrics_generator and self.lyrics_generator.is_busy)
            or (self.whisper_transcriber and self.whisper_transcriber.is_busy)
        )

    @property
    def available_modes(self) -> list[str]:
        modes = ["audio"]
        if self.v2_model_ready:
            modes.append("cold_start")
        if self.v3_model_ready:
            modes.append("v3_mert")
        modes.append("fused")
        return modes

    def radar_profile_from_raw(self, raw_vals: Sequence[float]) -> list[dict[str, Any]]:
        profile = []
        for idx, spec in enumerate(RADAR_AXIS_SPECS):
            raw = float(raw_vals[idx])
            lo = self.radar_bounds[idx]["p05"]
            hi = self.radar_bounds[idx]["p95"]
            norm = float(np.clip((raw - lo) / (hi - lo) if hi > lo else 0.5, 0.0, 1.0))
            profile.append(
                {
                    "key": spec["key"],
                    "label": spec["label"],
                    "unit": spec["unit"],
                    "description": spec["description"],
                    "raw_value": raw,
                    "normalized": norm,
                    "p05": lo,
                    "p95": hi,
                }
            )
        return profile

    def radar_profile(self, track_id: int) -> list[dict[str, Any]]:
        return self.radar_profile_from_raw(self.radar_raw_by_id[track_id])

    def radar_profile_from_features(self, features: Sequence[float]) -> list[dict[str, Any]]:
        return self.radar_profile_from_raw(_compute_raw_radar_vector(features))

    def _build_neighbor_rows(self, neighbors: Sequence[Any]) -> list[dict[str, Any]]:
        neighbor_rows = []
        for rank, item in enumerate(neighbors, start=1):
            meta = self.meta_by_id[item.track_id]
            full_blend = self.genre_blend_by_id.get(item.track_id, [])
            neighbor_rows.append(
                {
                    "rank": rank,
                    "track_id": item.track_id,
                    "cosine_distance": item.cosine_distance,
                    "cosine_similarity": item.cosine_similarity,
                    "title": meta["title"],
                    "artist_name": meta["artist_name"],
                    "genre": meta["genre"],
                    "album_title": meta["album_title"],
                    "license": meta["license"],
                    "analyzed_duration_s": meta["analyzed_duration_s"],
                    "genre_blend": full_blend[:2],
                    "radar": self.radar_profile(item.track_id),
                }
            )
        return neighbor_rows

    def get_catalog_dna(self, track_id: int) -> dict[str, Any]:
        tid = int(track_id)
        with self.cache_lock:
            cached = self.dna_cache_by_id.get(tid)
            if cached is not None:
                return cached

        meta = self.meta_by_id[tid]
        fallback_dur = float(meta.get("analyzed_duration_s") or 30.0)
        genre_blend = list(self.genre_blend_by_id.get(tid, []))
        source_duration_s = fallback_dur
        segments: list[dict[str, Any]] = []

        try:
            mp3_path = audio_path_for_track(tid, self.audio_dir)
        except ValueError:
            mp3_path = None

        if mp3_path is not None and mp3_path.is_file():
            source_duration_s = _probe_source_duration_s(mp3_path, fallback_dur)
            if self.v2_retriever is not None and self.v2_retriever.has_classifier:
                settings = ExtractionSettings()
                try:
                    y, _ = decode_audio_excerpt(mp3_path, settings)
                    segments = _compute_windowed_segments(y, settings, self.v2_retriever, genre_blend)
                except (sf.LibsndfileError, OSError, ValueError, RuntimeError):
                    segments = (
                        [{"start_s": 0.0, "end_s": round(fallback_dur, 2), "blend": genre_blend}]
                        if genre_blend
                        else []
                    )
        elif genre_blend:
            segments = [{"start_s": 0.0, "end_s": round(fallback_dur, 2), "blend": genre_blend}]

        result = {
            "genre_blend": genre_blend,
            "segments": segments,
            "source_duration_s": round(float(source_duration_s), 2),
        }
        with self.cache_lock:
            self.dna_cache_by_id[tid] = result
        return result

    def _resolve_catalog_index(self, mode: str) -> CosineKNNIndex:
        index_by_mode: dict[str, CosineKNNIndex | None] = {
            "audio": self.audio_index,
            "cold_start": self.cold_start_index,
            "v3_mert": self.v3_index,
            "fused": self.fused_index,
        }
        if mode not in index_by_mode:
            raise ValueError("mode must be 'audio', 'cold_start', 'v3_mert', or 'fused'")
        selected = index_by_mode[mode]
        if selected is None:
            raise ValueError(f"Retriever for mode {mode!r} is not loaded on this server")
        return selected

    def query_neighbors(
        self,
        track_id: int,
        mode: str = "audio",
        k: int = 10,
        exclude_same_artist: bool = False,
        include_dna: bool = False,
    ) -> dict[str, Any]:
        tid = int(track_id)
        if tid not in self.meta_by_id:
            raise KeyError(f"Track ID {tid} not found in catalog")
        index = self._resolve_catalog_index(mode)
        k_clamped = max(1, min(int(k), 50))

        exclude_ids: list[int] = []
        if exclude_same_artist:
            q_artist = self.meta_by_id[tid].get("artist_id")
            if q_artist is not None:
                exclude_ids = [
                    other_id
                    for other_id, meta in self.meta_by_id.items()
                    if meta.get("artist_id") == q_artist and other_id != tid
                ]

        neighbors = index.query_by_id(track_id=tid, k=k_clamped, exclude_track_ids=exclude_ids)
        neighbor_rows = self._build_neighbor_rows(neighbors)

        q_meta = self.meta_by_id[tid]
        query_obj: dict[str, Any] = {
            **q_meta,
            "radar": self.radar_profile(tid),
        }
        if include_dna:
            query_obj.update(self.get_catalog_dna(tid))

        return {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "fusion_weight": self.fusion_weight if mode == "fused" else 0.0,
            "v2_model_ready": self.v2_model_ready,
            "v2_model_meta": self.v2_model_meta if mode == "cold_start" else None,
            "v3_model_ready": self.v3_model_ready,
            "v3_upload_ready": self.v3_upload_ready,
            "v3_model_meta": self.v3_model_meta if mode == "v3_mert" else None,
            "exclude_same_artist": bool(exclude_same_artist),
            "query": query_obj,
            "neighbors": neighbor_rows,
        }

    def query_uploaded_entry(
        self,
        entry: dict[str, Any],
        filename: str,
        mode: str = "audio",
        k: int = 10,
    ) -> dict[str, Any]:
        if mode not in ("audio", "cold_start", "v3_mert"):
            raise ValueError("Uploaded clips support 'audio', 'cold_start', or 'v3_mert' mode only")
        if mode == "cold_start" and (self.cold_start_index is None or self.v2_retriever is None):
            raise ValueError("Cold-start v2 retriever is not loaded on this server")
        if mode == "v3_mert" and self.v3_index is None:
            raise ValueError("v3 MERT retriever is not loaded on this server")
        if self.scaler is None:
            raise ValueError("Audio scaler is not loaded on this server")

        k_clamped = max(1, min(int(k), 50))
        vec54 = np.asarray(entry["features"], dtype=np.float64).reshape(1, -1)
        if mode == "audio":
            q_vec = self.scaler.transform(vec54)[0]
            neighbors = self.audio_index.query_by_vector(q_vec, k=k_clamped)
        elif mode == "cold_start":
            assert self.cold_start_index is not None and self.v2_retriever is not None
            q_vec = self.v2_retriever.transform_cold_start(vec54)[0]
            neighbors = self.cold_start_index.query_by_vector(q_vec, k=k_clamped)
        else:
            assert self.v3_index is not None
            v3_vec = entry.get("v3_embedding")
            if v3_vec is None:
                raise ValueError(
                    "v3 MERT embedding is unavailable for this uploaded clip; "
                    "re-upload in v3 MERT mode or switch to Audio/v2 mode."
                )
            neighbors = self.v3_index.query_by_vector(
                np.asarray(v3_vec, dtype=np.float64), k=k_clamped
            )

        return {
            "schema_version": SCHEMA_VERSION,
            "clip": {
                "sha256": entry["sha256"],
                "filename": filename,
                "analyzed_duration_s": entry["analyzed_duration_s"],
                "source_duration_s": entry["source_duration_s"],
            },
            "genre_blend": entry["genre_blend"],
            "segments": entry["segments"],
            "radar": entry["radar"],
            "mode": mode,
            "v2_model_ready": self.v2_model_ready,
            "v2_model_meta": self.v2_model_meta if mode == "cold_start" else None,
            "v3_model_ready": self.v3_model_ready,
            "v3_upload_ready": self.v3_upload_ready,
            "v3_model_meta": self.v3_model_meta if mode == "v3_mert" else None,
            "neighbors": self._build_neighbor_rows(neighbors),
        }

    def get_cached_upload(self, sha256: str) -> dict[str, Any] | None:
        with self.cache_lock:
            entry = self.upload_cache.get(sha256)
            if entry is not None:
                self.upload_cache.move_to_end(sha256)
            return entry

    def store_cached_upload(self, sha256: str, entry: dict[str, Any]) -> None:
        with self.cache_lock:
            self.upload_cache[sha256] = entry
            self.upload_cache.move_to_end(sha256)
            while len(self.upload_cache) > _UPLOAD_CACHE_MAX:
                self.upload_cache.popitem(last=False)


def load_dashboard_state(
    catalog_manifest_json: Path,
    catalog_features_csv: Path,
    dev_scaler_json: Path,
    audio_dir: Path,
    fusion_weight: float = 1.0,
    lyrics_generator: OnDemandLyricsGenerator | None = None,
    v2_model_dir: Path | None = None,
    v3_model_dir: Path | None = None,
    whisper_transcriber: WhisperLyricsTranscriber | None = None,
) -> DashboardState:
    """Load catalog features, dev-fitted scaler, and shared exact cosine KNN indices."""
    manifest = json.loads(Path(catalog_manifest_json).read_text(encoding="utf-8"))
    meta_by_id: dict[int, dict[str, Any]] = {
        int(rec["track_id"]): rec for rec in manifest["selected_tracks"]
    }

    features_df = pd.read_csv(catalog_features_csv)
    features_df = features_df[features_df["track_id"].isin(meta_by_id)].reset_index(drop=True)
    track_ids = tuple(int(t) for t in features_df["track_id"].tolist())

    scaler = AudioPreprocessor.load(dev_scaler_json, expected_feature_names=FEATURE_NAMES)
    raw_audio = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    audio_scaled = scaler.transform(raw_audio)

    genre_order = tuple(sorted(features_df["genre"].astype(str).unique().tolist()))
    genre_ohe = encode_genre_onehot(features_df["genre"].astype(str).tolist(), genre_order)
    fused_vecs = build_fused_vectors(audio_scaled, genre_ohe, fusion_weight=fusion_weight)

    audio_index = CosineKNNIndex(track_ids, audio_scaled)
    fused_index = CosineKNNIndex(track_ids, fused_vecs)

    v2_retriever: EnhancedAudioRetriever | None = None
    cold_start_index: CosineKNNIndex | None = None
    v2_model_meta: dict[str, Any] | None = None
    genre_blend_by_id: dict[int, list[dict[str, Any]]] = {}
    if v2_model_dir is not None:
        v2_retriever = EnhancedAudioRetriever.load(
            Path(v2_model_dir), expected_feature_names=FEATURE_NAMES
        )
        cold_start_vecs = v2_retriever.transform_cold_start(raw_audio)
        cold_start_index = CosineKNNIndex(track_ids, cold_start_vecs)
        v2_model_meta = {
            "protocol_version": "eval_protocol_v2",
            "svm_c": v2_retriever.svm_c,
            "alpha": v2_retriever.alpha,
        }
        if v2_retriever.has_classifier and getattr(v2_retriever, "genre_order_", ()):
            probs_all = v2_retriever.predict_genre_proba(raw_audio)
            clf_genres = tuple(v2_retriever.genre_order_)
            genre_blend_by_id = {
                tid: _format_genre_blend(clf_genres, probs_all[row_idx])
                for row_idx, tid in enumerate(track_ids)
            }

    # Compute 5th-95th percentile radar bounds strictly on development tracks when split exists.
    raw_radar = _compute_raw_radar_matrix(features_df)
    if "split" in features_df.columns and features_df["split"].isin(["training", "validation"]).any():
        bounds_mat = raw_radar[features_df["split"].isin(["training", "validation"]).to_numpy()]
    else:
        bounds_mat = raw_radar

    radar_bounds = [
        {
            "p05": float(np.quantile(bounds_mat[:, i], 0.05)),
            "p95": float(np.quantile(bounds_mat[:, i], 0.95)),
        }
        for i in range(len(RADAR_AXIS_SPECS))
    ]
    radar_raw_by_id = {
        tid: [float(v) for v in raw_radar[row_idx]]
        for row_idx, tid in enumerate(track_ids)
    }

    conditioning_by_id = {
        int(row["track_id"]): extract_conditioning_values(row)
        for _, row in features_df.iterrows()
    }

    v3_index: CosineKNNIndex | None = None
    v3_model_meta: dict[str, Any] | None = None
    v3_embedder: MERTv3Embedder | None = None
    if v3_model_dir is not None:
        v3_dir = Path(v3_model_dir)
        v3_index, v3_model_meta = load_v3_catalog_index(v3_dir, track_ids)
        proj_path = v3_dir / V3_PROJECTION_FILENAME
        if proj_path.is_file():
            v3_embedder = MERTv3Embedder(
                proj_path,
                model_name=str(v3_model_meta.get("backbone", "m-a-p/MERT-v1-330M")),
            )

    return DashboardState(
        audio_dir=Path(audio_dir).resolve(),
        genre_order=genre_order,
        fusion_weight=float(fusion_weight),
        track_ids=track_ids,
        meta_by_id=meta_by_id,
        radar_raw_by_id=radar_raw_by_id,
        radar_bounds=radar_bounds,
        conditioning_by_id=conditioning_by_id,
        audio_index=audio_index,
        fused_index=fused_index,
        scaler=scaler,
        v2_retriever=v2_retriever,
        cold_start_index=cold_start_index,
        v2_model_meta=v2_model_meta,
        v3_index=v3_index,
        v3_model_meta=v3_model_meta,
        v3_embedder=v3_embedder,
        genre_blend_by_id=genre_blend_by_id,
        lyrics_generator=lyrics_generator,
        whisper_transcriber=whisper_transcriber,
    )


def _is_ascii_uint(raw: str) -> bool:
    return bool(raw) and raw.isascii() and raw.isdigit()


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _discover_local_assets() -> dict[str, Any]:
    resolved = STATIC_DIR.resolve()
    fonts_dir = resolved / "fonts"
    fonts = (
        sorted(p.name for p in fonts_dir.glob("*.woff2") if p.is_file())
        if fonts_dir.is_dir()
        else []
    )
    has_gsap = (resolved / "vendor" / "gsap.min.js").is_file()
    return {"gsap": has_gsap, "fonts": fonts}


def _resolve_static_route(path: str) -> tuple[str, str] | None:
    """Resolve an allow-listed static asset path to `(relative_file, content_type)`."""
    if path in ("/", "/index.html"):
        return "index.html", "text/html; charset=utf-8"
    if path == "/style.css":
        return "style.css", "text/css; charset=utf-8"
    if path == "/icons.svg":
        return "icons.svg", "image/svg+xml; charset=utf-8"
    if path in ("/favicon.ico", "/tarb_logo.ico"):
        return "tarb_logo.ico", "image/x-icon"
    if path.startswith("/js/"):
        name = path[len("/js/") :]
        if _SAFE_JS_RE.match(name) and ".." not in name:
            return f"js/{name}", "application/javascript; charset=utf-8"
        return None
    if path.startswith("/vendor/"):
        name = path[len("/vendor/") :]
        if _SAFE_JS_RE.match(name) and ".." not in name:
            return f"vendor/{name}", "application/javascript; charset=utf-8"
        return None
    if path.startswith("/fonts/"):
        name = path[len("/fonts/") :]
        if _SAFE_WOFF2_RE.match(name) and ".." not in name:
            return f"fonts/{name}", "font/woff2"
        return None
    return None


def _serve_static_file(
    handler: BaseHTTPRequestHandler, filename: str, content_type: str, head_only: bool = False
) -> None:
    resolved_static = STATIC_DIR.resolve()
    target = (resolved_static / filename).resolve()
    if not target.is_relative_to(resolved_static) or not target.is_file():
        handler.send_error(HTTPStatus.NOT_FOUND, "Asset not found")
        return
    body = target.read_bytes()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("X-Frame-Options", "DENY")
    handler.send_header("Content-Security-Policy", _CSP_POLICY)
    handler.end_headers()
    if not head_only:
        handler.wfile.write(body)


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse an RFC 9110 single byte-range header; return `(start, end)` or None if invalid."""
    if file_size <= 0:
        return None
    match = _RANGE_RE.match(range_header.strip())
    if not match:
        return None
    start_s, end_s = match.groups()
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix_len = int(end_s)
        if suffix_len <= 0:
            return None
        start = max(0, file_size - suffix_len)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
    if start < 0 or start > end or start >= file_size:
        return None
    return start, end


def _serve_audio_file(
    handler: BaseHTTPRequestHandler, state: DashboardState, raw_tid: str, head_only: bool = False
) -> None:
    if not _is_ascii_uint(raw_tid):
        handler.send_error(HTTPStatus.BAD_REQUEST, "Invalid track ID")
        return
    tid = int(raw_tid)
    if tid not in state.meta_by_id:
        handler.send_error(HTTPStatus.NOT_FOUND, "Track not in catalog")
        return
    try:
        mp3_path = audio_path_for_track(tid, state.audio_dir)
    except ValueError:
        handler.send_error(HTTPStatus.BAD_REQUEST, "Invalid track ID")
        return
    if not mp3_path.is_file():
        handler.send_error(HTTPStatus.NOT_FOUND, "Audio file missing")
        return

    file_size = mp3_path.stat().st_size
    if file_size <= 0:
        handler.send_error(HTTPStatus.NOT_FOUND, "Empty audio file")
        return

    range_header = handler.headers.get("Range")
    start = 0
    end = file_size - 1
    status = HTTPStatus.OK

    if range_header:
        parsed_range = _parse_byte_range(range_header, file_size)
        if parsed_range is None:
            handler.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            handler.send_header("Content-Range", f"bytes */{file_size}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        start, end = parsed_range
        status = HTTPStatus.PARTIAL_CONTENT

    length = end - start + 1
    handler.send_response(status)
    handler.send_header("Content-Type", "audio/mpeg")
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(length))
    if status == HTTPStatus.PARTIAL_CONTENT:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    if not head_only:
        try:
            with mp3_path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(_AUDIO_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _read_json_post_body(handler: BaseHTTPRequestHandler) -> tuple[dict[str, Any] | None, int, str]:
    """Validate JSON Content-Type, Content-Length cap, and decode a JSON object body."""
    content_type = (handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if content_type != "application/json":
        return None, HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json"

    raw_len = (handler.headers.get("Content-Length") or "").strip()
    if not _is_ascii_uint(raw_len):
        return None, HTTPStatus.BAD_REQUEST, "Missing or invalid Content-Length"
    body_len = int(raw_len)
    if body_len == 0 or body_len > _MAX_POST_BYTES:
        return (
            None,
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE if body_len > _MAX_POST_BYTES else HTTPStatus.BAD_REQUEST,
            f"JSON body must be between 1 and {_MAX_POST_BYTES} bytes",
        )

    raw_bytes = handler.rfile.read(body_len)
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, HTTPStatus.BAD_REQUEST, "Malformed JSON body"
    if not isinstance(parsed, dict):
        return None, HTTPStatus.BAD_REQUEST, "JSON body must be an object"
    return parsed, HTTPStatus.OK, ""


def _tag_record_mode(record: dict[str, Any], default_mode: str = "synthesized") -> dict[str, Any]:
    if "mode" in record:
        return record
    return {"mode": default_mode, **record}


def _prewarm_opposite_translation_async(
    state: DashboardState, tid: int, probe: dict[str, Any] | None
) -> None:
    """Silently pre-translate a vocal track into the opposite language on GPU while the user listens."""
    if (
        probe is None
        or state.whisper_transcriber is None
        or not state.whisper_transcriber.allow_prefetch
    ):
        return
    gen = state.lyrics_generator
    if gen is None or not gen.is_ready or gen.is_busy:
        return
    if not (probe.get("has_vocals") and str(probe.get("lyrics_text") or "").strip()):
        return
    with state.cache_lock:
        if tid in state.in_flight_prewarm_ids:
            return
        state.in_flight_prewarm_ids.add(tid)

    def _run() -> None:
        try:
            _background_prepare_lyrics_if_idle(state, tid, probe)
        finally:
            with state.cache_lock:
                state.in_flight_prewarm_ids.discard(tid)

    threading.Thread(target=_run, name=f"tarb-prewarm-tr-{tid}", daemon=True).start()


def _handle_get_lyrics(
    handler: BaseHTTPRequestHandler, state: DashboardState, params: dict[str, list[str]]
) -> None:
    lang = params.get("lang", ["en"])[0].strip().lower()
    if lang not in ALLOWED_LANGUAGES:
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "lang must be 'en' or 'ar'"})
        return

    raw_sha = params.get("sha256", [""])[0].strip().lower()
    if raw_sha:
        if not _SHA256_RE.match(raw_sha):
            _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "Invalid sha256"})
            return
        entry = state.get_cached_upload(raw_sha)
        if entry is None:
            _send_json(handler, HTTPStatus.NOT_FOUND, {"error": "Uploaded clip expired"})
            return
        cached_rec = (entry.get("lyrics_by_lang") or {}).get(lang)
        _send_json(
            handler,
            HTTPStatus.OK,
            {
                "cached": cached_rec is not None,
                "generator_ready": state.lyrics_ready,
                "whisper_ready": state.whisper_ready,
                "generation_busy": state.lyrics_busy,
                "sha256": raw_sha,
                "language": lang,
                **({"record": cached_rec} if cached_rec is not None else {}),
            },
        )
        return

    raw_tid = params.get("track_id", [""])[0].strip()
    if not _is_ascii_uint(raw_tid):
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "track_id must be an integer"})
        return
    tid = int(raw_tid)
    if tid not in state.meta_by_id:
        _send_json(handler, HTTPStatus.NOT_FOUND, {"error": f"Track ID {tid} not found"})
        return

    record: dict[str, Any] | None = None
    probe: dict[str, Any] | None = None
    if state.whisper_transcriber is not None:
        probe = state.whisper_transcriber.get_cached_probe(tid)
        record = state.whisper_transcriber.get_cached_for_language(tid, lang)
    if (
        record is None
        and probe is not None
        and probe.get("has_vocals")
        and state.lyrics_generator is not None
    ):
        record = state.lyrics_generator.get_cached_translation(tid, lang, probe)
    if (
        record is None
        and not (probe is not None and probe.get("has_vocals"))
        and state.lyrics_generator is not None
    ):
        synth_rec = state.lyrics_generator.get_cached(tid, lang)
        if synth_rec is not None:
            record = _tag_record_mode(synth_rec, "synthesized")

    if (
        record is not None
        and record.get("mode") == "transcribed"
        and probe is not None
    ):
        _prewarm_opposite_translation_async(state, tid, probe)

    _send_json(
        handler,
        HTTPStatus.OK,
        {
            "cached": record is not None,
            "generator_ready": state.lyrics_ready,
            "whisper_ready": state.whisper_ready,
            "generation_busy": state.lyrics_busy,
            "track_id": tid,
            "language": lang,
            **({"record": record} if record is not None else {}),
        },
    )


def _resolve_catalog_hybrid_lyrics(
    state: DashboardState, tid: int, lang: str, regenerate: bool
) -> tuple[dict[str, Any], bool]:
    """Run 3-pass Whisper transcription first; translate real vocals across EN/AR; synthesize only instrumentals."""
    probe: dict[str, Any] | None = None
    if state.whisper_ready and state.whisper_transcriber is not None:
        mp3_path = audio_path_for_track(tid, state.audio_dir)
        if mp3_path.is_file():
            probe, probe_cached = state.whisper_transcriber.probe_catalog_track(
                tid, mp3_path, regenerate=regenerate
            )
            if probe_matches_language(probe, lang):
                _prewarm_opposite_translation_async(state, tid, probe)
                return format_transcribed_record(probe, language=lang, track_id=tid), probe_cached

    gen = state.lyrics_generator
    if gen is None:
        raise FileNotFoundError(
            "No sung vocals detected in this track, and offline lyric synthesizer is not configured."
        )
    if probe is not None and probe.get("has_vocals") and str(probe.get("lyrics_text") or "").strip():
        return gen.translate_synced_lyrics(
            track_id=tid,
            probe=probe,
            target_lang=lang,
            regenerate=regenerate,
        )
    record, cached = gen.generate(
        track_id=tid,
        conditioning=state.conditioning_by_id[tid],
        language=lang,
        regenerate=regenerate,
    )
    return _tag_record_mode(record, "synthesized"), cached


def _resolve_upload_hybrid_lyrics(
    state: DashboardState, entry: dict[str, Any], lang: str, regenerate: bool
) -> tuple[dict[str, Any], bool]:
    """Run Whisper transcription, synced cross-language translation, or ephemeral synthesis on an uploaded clip."""
    lyrics_map: dict[str, dict[str, Any]] = entry.setdefault("lyrics_by_lang", {})
    if not regenerate and lang in lyrics_map:
        return lyrics_map[lang], True

    sha256 = str(entry["sha256"])
    probe: dict[str, Any] | None = None
    if state.whisper_ready and state.whisper_transcriber is not None and entry.get("raw_bytes"):
        probe = entry.get("whisper_probe") if not regenerate else None
        if probe is None:
            probe = state.whisper_transcriber.probe_uploaded_bytes(
                entry["raw_bytes"], str(entry.get("suffix") or ".mp3")
            )
            entry["whisper_probe"] = probe
        if probe_matches_language(probe, lang):
            rec = format_transcribed_record(probe, language=lang, track_id=None)
            lyrics_map[lang] = rec
            return rec, False

    gen = state.lyrics_generator
    if gen is None or not gen.is_ready:
        raise FileNotFoundError(
            "No sung vocals detected in this clip, and offline lyric synthesizer is not configured."
        )
    if probe is not None and probe.get("has_vocals") and str(probe.get("lyrics_text") or "").strip():
        rec = gen.translate_synced_ephemeral(
            sha256=sha256,
            probe=probe,
            target_lang=lang,
        )
        lyrics_map[lang] = rec
        return rec, False
    rec = gen.generate_ephemeral(
        sha256=sha256,
        conditioning=entry["conditioning"],
        language=lang,
    )
    lyrics_map[lang] = rec
    return rec, False


def _handle_post_generate_lyrics(handler: BaseHTTPRequestHandler, state: DashboardState) -> None:
    body, status_code, err = _read_json_post_body(handler)
    if body is None:
        _send_json(handler, status_code, {"error": err})
        return

    raw_lang = body.get("lang", "en")
    if not isinstance(raw_lang, str) or raw_lang.strip().lower() not in ALLOWED_LANGUAGES:
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "lang must be 'en' or 'ar'"})
        return
    lang = raw_lang.strip().lower()

    regenerate = body.get("regenerate", False)
    if not isinstance(regenerate, bool):
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "regenerate must be a boolean"})
        return

    raw_sha = body.get("sha256")
    upload_entry: dict[str, Any] | None = None
    tid: int | None = None
    if raw_sha is not None:
        if not isinstance(raw_sha, str) or not _SHA256_RE.match(raw_sha.strip().lower()):
            _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "sha256 must be a 64-char hex digest"})
            return
        upload_entry = state.get_cached_upload(raw_sha.strip().lower())
        if upload_entry is None:
            _send_json(handler, HTTPStatus.NOT_FOUND, {"error": "Uploaded clip expired; re-upload to analyze"})
            return
    else:
        raw_tid = body.get("track_id")
        if isinstance(raw_tid, bool) or not isinstance(raw_tid, int) or raw_tid < 0:
            _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "track_id must be a non-negative integer"})
            return
        if raw_tid not in state.meta_by_id:
            _send_json(handler, HTTPStatus.NOT_FOUND, {"error": f"Track ID {raw_tid} not found"})
            return
        tid = raw_tid

    if state.lyrics_generator is None and not state.whisper_ready:
        _send_json(
            handler,
            HTTPStatus.SERVICE_UNAVAILABLE,
            {"error": "Offline lyric generator is not configured on this server."},
        )
        return

    try:
        if upload_entry is not None:
            record, cached = _resolve_upload_hybrid_lyrics(state, upload_entry, lang, regenerate)
        else:
            assert tid is not None
            record, cached = _resolve_catalog_hybrid_lyrics(state, tid, lang, regenerate)
    except GenerationBusyError as exc:
        _send_json(handler, HTTPStatus.CONFLICT, {"error": str(exc)})
        return
    except LyricsValidationError as exc:
        _send_json(
            handler,
            HTTPStatus.UNPROCESSABLE_ENTITY,
            {
                "error": str(exc),
                "attempts": exc.attempts,
                "attempt_seeds": exc.attempt_seeds,
                "rejection_reasons": exc.rejection_reasons,
            },
        )
        return
    except FileNotFoundError as exc:
        _send_json(handler, HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        return
    except subprocess.TimeoutExpired:
        _send_json(
            handler,
            HTTPStatus.GATEWAY_TIMEOUT,
            {"error": "Offline lyric generation timed out before completing."},
        )
        return
    except RuntimeError as exc:
        _send_json(handler, HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        return

    _send_json(handler, HTTPStatus.OK, {"cached": cached, "record": record})


def _validate_upload_mode(state: DashboardState, mode: str) -> tuple[str, str] | None:
    """Return `(error_code, message)` if an upload retrieval mode is unsupported or unavailable."""
    if mode not in ("audio", "cold_start", "v3_mert"):
        return "invalid_mode", "Uploaded clips support 'audio', 'cold_start', or 'v3_mert' mode only."
    if mode == "cold_start" and not state.v2_model_ready:
        return "model_unavailable", "Genre-aware v2 model is not loaded on this server."
    if mode == "v3_mert" and (not state.v3_model_ready or state.v3_embedder is None):
        return "model_unavailable", "v3 MERT model is not loaded on this server."
    return None


@dataclass(frozen=True)
class _UploadRequest:
    """Validated metadata for a POST /api/analyze audio clip upload."""

    mode: str
    k: int
    filename: str
    suffix: str
    body_len: int


def _parse_upload_request(
    handler: BaseHTTPRequestHandler, state: DashboardState, params: dict[str, list[str]]
) -> tuple[_UploadRequest | None, tuple[int, dict[str, Any]] | None]:
    """Validate upload query parameters, MIME type, filename extension, and Content-Length."""
    mode = params.get("mode", ["audio"])[0].strip()
    mode_err = _validate_upload_mode(state, mode)
    if mode_err is not None:
        err_code, err_msg = mode_err
        return None, (
            HTTPStatus.BAD_REQUEST,
            {"error": err_code, "message": err_msg, "detail": {"mode": mode}},
        )

    raw_k = params.get("k", ["10"])[0].strip()
    if not _is_ascii_uint(raw_k):
        return None, (
            HTTPStatus.BAD_REQUEST,
            {"error": "invalid_k", "message": "k must be a positive integer.", "detail": {"k": raw_k}},
        )

    content_type = (handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    suffix = _ALLOWED_AUDIO_MIME_TO_SUFFIX.get(content_type)
    if suffix is None:
        return None, (
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            {
                "error": "unsupported_type",
                "message": "That file type isn't supported. Use MP3, WAV, FLAC or OGG.",
                "detail": {"content_type": content_type},
            },
        )

    filename, fname_ext = _sanitize_upload_filename(handler.headers.get("X-Filename"), suffix)
    if fname_ext is not None and fname_ext not in _ALLOWED_AUDIO_EXTENSIONS:
        return None, (
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
            {
                "error": "unsupported_type",
                "message": "That file type isn't supported. Use MP3, WAV, FLAC or OGG.",
                "detail": {"extension": fname_ext},
            },
        )
    if fname_ext in _ALLOWED_AUDIO_EXTENSIONS:
        suffix = fname_ext

    raw_len = (handler.headers.get("Content-Length") or "").strip()
    if not _is_ascii_uint(raw_len):
        return None, (
            HTTPStatus.BAD_REQUEST,
            {"error": "invalid_content_length", "message": "Missing or invalid Content-Length.", "detail": {}},
        )
    body_len = int(raw_len)
    if body_len > _MAX_UPLOAD_BYTES:
        return None, (
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            {
                "error": "file_too_large",
                "message": "That file is over 15 MB. Trim it to a 30-second clip and try again.",
                "detail": {"max_bytes": _MAX_UPLOAD_BYTES, "content_length": body_len},
            },
        )
    if body_len == 0:
        return None, (
            HTTPStatus.BAD_REQUEST,
            {"error": "empty_body", "message": "No audio data was received.", "detail": {}},
        )

    return _UploadRequest(mode=mode, k=int(raw_k), filename=filename, suffix=suffix, body_len=body_len), None


def _map_extraction_rejection(
    result: Any, settings: ExtractionSettings
) -> tuple[int, dict[str, Any]]:
    """Map an extraction failure reason into its documented HTTP status and JSON error payload."""
    reason = result.reject_reason or "decode_error"
    if reason.startswith("audio_too_short"):
        dur = float(result.analyzed_duration_s or 0.0)
        return (
            HTTPStatus.BAD_REQUEST,
            {
                "error": "audio_too_short",
                "message": f"This clip is {dur:.1f} s long. Song DNA needs at least 5 seconds.",
                "detail": {
                    "analyzed_duration_s": round(dur, 2),
                    "min_duration_s": settings.min_duration_s,
                },
            },
        )
    if reason.startswith("audio_silent"):
        return (
            HTTPStatus.UNPROCESSABLE_ENTITY,
            {
                "error": "audio_silent",
                "message": "We couldn't hear anything in this clip. It looks silent.",
                "detail": {"reject_reason": reason},
            },
        )
    return (
        HTTPStatus.UNPROCESSABLE_ENTITY,
        {
            "error": "decode_failed",
            "message": "This file couldn't be decoded. It may be corrupted or DRM-protected.",
            "detail": {"reject_reason": reason},
        },
    )


def _build_upload_entry(
    tmp_path: Path,
    raw_bytes: bytes,
    suffix: str,
    sha256: str,
    mode: str,
    state: DashboardState,
) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
    """Extract SongDNA features, optional v2 genre timeline, and optional v3 MERT embedding."""
    settings = ExtractionSettings()
    result = extract_songdna(tmp_path, settings=settings, audio_sha256=sha256)
    if not result.ok or result.features is None:
        return None, _map_extraction_rejection(result, settings)

    analyzed_dur = float(result.analyzed_duration_s or 0.0)
    source_dur = _probe_source_duration_s(tmp_path, analyzed_dur)
    vec54 = np.asarray(result.features, dtype=np.float64)
    radar = state.radar_profile_from_features(vec54)

    genre_blend: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    if state.v2_retriever is not None and state.v2_retriever.has_classifier:
        clf_genres = tuple(getattr(state.v2_retriever, "genre_order_", ()))
        if clf_genres:
            probs = state.v2_retriever.predict_genre_proba(vec54.reshape(1, -1))[0]
            genre_blend = _format_genre_blend(clf_genres, probs)
            try:
                y, _ = decode_audio_excerpt(tmp_path, settings)
                segments = _compute_windowed_segments(y, settings, state.v2_retriever, genre_blend)
            except (sf.LibsndfileError, OSError, ValueError, RuntimeError):
                segments = [
                    {
                        "start_s": 0.0,
                        "end_s": round(analyzed_dur, 2),
                        "blend": list(genre_blend),
                    }
                ]

    v3_embedding: tuple[float, ...] | None = None
    if mode == "v3_mert" and state.v3_embedder is not None:
        try:
            v3_vec = state.v3_embedder.embed_audio_file(tmp_path)
            v3_embedding = tuple(float(v) for v in v3_vec)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            return None, (
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "error": "v3_backbone_unavailable",
                    "message": (
                        "Offline MERT-v1-330M backbone is not cached locally for new uploads. "
                        "Catalog v3 MERT search works instantly; use Audio (v1) or v2 Supervised for uploads."
                    ),
                    "detail": {"reason": str(exc)},
                },
            )

    conditioning = extract_conditioning_values(
        pd.Series({name: float(val) for name, val in zip(FEATURE_NAMES, vec54, strict=True)})
    )
    entry = {
        "sha256": sha256,
        "raw_bytes": raw_bytes,
        "suffix": suffix,
        "features": tuple(float(v) for v in vec54),
        "conditioning": conditioning,
        "lyrics_by_lang": {},
        "analyzed_duration_s": round(analyzed_dur, 2),
        "source_duration_s": round(source_dur, 2),
        "genre_blend": genre_blend,
        "segments": segments,
        "radar": radar,
        "v3_embedding": v3_embedding,
    }
    return entry, None


def _handle_post_analyze(
    handler: BaseHTTPRequestHandler, state: DashboardState, params: dict[str, list[str]]
) -> None:
    req, parse_err = _parse_upload_request(handler, state, params)
    if parse_err is not None or req is None:
        assert parse_err is not None
        _send_json(handler, parse_err[0], parse_err[1])
        return

    raw_bytes = handler.rfile.read(req.body_len)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    cached_entry = state.get_cached_upload(sha256)
    if cached_entry is not None and (req.mode != "v3_mert" or cached_entry.get("v3_embedding") is not None):
        payload = state.query_uploaded_entry(cached_entry, filename=req.filename, mode=req.mode, k=req.k)
        _send_json(handler, HTTPStatus.OK, payload)
        return

    if not state.analyze_lock.acquire(blocking=False):
        _send_json(
            handler,
            HTTPStatus.CONFLICT,
            {"error": "server_busy", "message": "Another analysis is running. Try again in a moment.", "detail": {}},
        )
        return

    try:
        with tempfile.TemporaryDirectory(prefix="tarb_upload_") as tmp_dir:
            tmp_path = Path(tmp_dir) / f"clip{req.suffix}"
            tmp_path.write_bytes(raw_bytes)
            entry, error_response = _build_upload_entry(
                tmp_path, raw_bytes, req.suffix, sha256, req.mode, state
            )
            if entry is not None:
                state.store_cached_upload(sha256, entry)
    finally:
        state.analyze_lock.release()

    if error_response is not None:
        _send_json(handler, error_response[0], error_response[1])
        return

    assert entry is not None
    payload = state.query_uploaded_entry(entry, filename=req.filename, mode=req.mode, k=req.k)
    _send_json(handler, HTTPStatus.OK, payload)


def _handle_get_analyze(
    handler: BaseHTTPRequestHandler, state: DashboardState, params: dict[str, list[str]]
) -> None:
    sha256 = params.get("sha256", [""])[0].strip().lower()
    if not _SHA256_RE.match(sha256):
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "invalid_sha256", "message": "Invalid clip hash.", "detail": {}})
        return
    entry = state.get_cached_upload(sha256)
    if entry is None:
        _send_json(handler, HTTPStatus.NOT_FOUND, {"error": "clip_expired", "message": "Clip is no longer cached.", "detail": {}})
        return
    mode = params.get("mode", ["audio"])[0].strip()
    raw_k = params.get("k", ["10"])[0].strip()
    if not _is_ascii_uint(raw_k):
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "invalid_k", "message": "k must be a positive integer.", "detail": {}})
        return
    filename, _ = _sanitize_upload_filename(params.get("filename", [""])[0], ".mp3")
    try:
        payload = state.query_uploaded_entry(entry, filename=filename, mode=mode, k=int(raw_k))
    except ValueError as exc:
        _send_json(handler, HTTPStatus.BAD_REQUEST, {"error": "invalid_mode", "message": str(exc), "detail": {}})
        return
    _send_json(handler, HTTPStatus.OK, payload)


def _background_prepare_lyrics_if_idle(
    state: DashboardState, tid: int, probe: dict[str, Any]
) -> None:
    """Pre-cache lyrics + synced translation permanently on disk while the server is idle."""
    gen = state.lyrics_generator
    if gen is None or not gen.is_ready or gen.is_busy:
        return
    try:
        if probe.get("has_vocals") and str(probe.get("lyrics_text") or "").strip():
            # Pre-translate real vocal tracks into the opposite language (EN <-> AR) once on GPU
            detected = str(probe.get("detected_language") or "en").lower()
            target_lang = "en" if detected.startswith("ar") else "ar"
            if gen.get_cached_translation(tid, target_lang, probe) is None:
                gen.translate_synced_lyrics(
                    track_id=tid,
                    probe=probe,
                    target_lang=target_lang,
                    regenerate=False,
                )
            return

        conditioning = state.conditioning_by_id.get(tid)
        if conditioning is None:
            return
        if gen.get_cached(tid, "en") is None:
            gen.generate(
                track_id=tid,
                conditioning=conditioning,
                language="en",
                regenerate=False,
            )
    except (
        GenerationBusyError,
        LyricsValidationError,
        FileNotFoundError,
        RuntimeError,
        subprocess.TimeoutExpired,
    ) as exc:
        logger.debug("Background lyrics prewarm skipped for track %s: %s", tid, exc)


def create_dashboard_server(
    state: DashboardState, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a localhost-only IPv4 HTTP server bound strictly to loopback."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"Dashboard must bind to 127.0.0.1 or localhost only, got {host!r}")

    class TarbDashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            static_target = _resolve_static_route(path)
            if static_target is not None:
                filename, content_type = static_target
                _serve_static_file(self, filename, content_type, head_only=True)
            elif path.startswith("/api/audio/"):
                _serve_audio_file(self, state, path[len("/api/audio/") :], head_only=True)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)
            if path == "/api/generate_lyrics":
                _handle_post_generate_lyrics(self, state)
                return
            if path == "/api/analyze":
                _handle_post_analyze(self, state, params)
                return
            _send_json(self, HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)

            static_target = _resolve_static_route(path)
            if static_target is not None:
                filename, content_type = static_target
                _serve_static_file(self, filename, content_type)
                return
            if path == "/api/catalog":
                raw_limit = params.get("limit", ["60"])[0].strip()
                if not _is_ascii_uint(raw_limit):
                    _send_json(
                        self, HTTPStatus.BAD_REQUEST, {"error": "limit must be a positive integer"}
                    )
                    return
                genre_filter = params.get("genre", [""])[0]
                query_text = params.get("q", [""])[0].strip().lower()
                limit = max(1, min(int(raw_limit), 200))
                matches = []
                for tid in state.track_ids:
                    meta = state.meta_by_id[tid]
                    if genre_filter and meta["genre"] != genre_filter:
                        continue
                    if query_text:
                        hay = f"{tid} {meta['title']} {meta['artist_name']}".lower()
                        if query_text not in hay:
                            continue
                    matches.append(
                        {
                            "track_id": tid,
                            "title": meta["title"],
                            "artist_name": meta["artist_name"],
                            "genre": meta["genre"],
                            "album_title": meta.get("album_title", ""),
                            "license": meta.get("license", ""),
                        }
                    )
                    if len(matches) >= limit:
                        break
                _send_json(
                    self,
                    HTTPStatus.OK,
                    {
                        "total_tracks": len(state.track_ids),
                        "genres": list(state.genre_order),
                        "fusion_weight": state.fusion_weight,
                        "v2_model_ready": state.v2_model_ready,
                        "v2_model_meta": state.v2_model_meta,
                        "v3_model_ready": state.v3_model_ready,
                        "v3_upload_ready": state.v3_upload_ready,
                        "v3_model_meta": state.v3_model_meta,
                        "available_modes": state.available_modes,
                        "generator_ready": state.lyrics_ready,
                        "whisper_ready": state.whisper_ready,
                        "local_assets": _discover_local_assets(),
                        "tracks": matches,
                    },
                )
                return
            if path == "/api/query":
                raw_tid = params.get("track_id", [""])[0].strip()
                if not _is_ascii_uint(raw_tid):
                    _send_json(self, HTTPStatus.BAD_REQUEST, {"error": "track_id must be an integer"})
                    return
                mode = params.get("mode", ["audio"])[0].strip()
                raw_k = params.get("k", ["10"])[0].strip()
                if not _is_ascii_uint(raw_k):
                    _send_json(self, HTTPStatus.BAD_REQUEST, {"error": "k must be a positive integer"})
                    return
                k_val = int(raw_k)
                exclude_artist = params.get("exclude_same_artist", ["0"])[0] in ("1", "true")
                include_tokens = {
                    tok.strip().lower()
                    for val in params.get("include", [])
                    for tok in val.split(",")
                    if tok.strip()
                }
                include_dna = "dna" in include_tokens
                try:
                    payload = state.query_neighbors(
                        track_id=int(raw_tid),
                        mode=mode,
                        k=k_val,
                        exclude_same_artist=exclude_artist,
                        include_dna=include_dna,
                    )
                except KeyError:
                    _send_json(self, HTTPStatus.NOT_FOUND, {"error": f"Track ID {raw_tid} not found"})
                    return
                except ValueError as exc:
                    _send_json(self, HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                _send_json(handler=self, status=HTTPStatus.OK, payload=payload)
                if state.whisper_transcriber is not None and include_dna:
                    all_neighbors = [
                        (int(n["track_id"]), audio_path_for_track(int(n["track_id"]), state.audio_dir))
                        for n in payload.get("neighbors", [])
                    ]
                    state.whisper_transcriber.schedule_prefetch(all_neighbors)
                return
            if path == "/api/analyze":
                _handle_get_analyze(self, state, params)
                return
            if path == "/api/lyrics":
                _handle_get_lyrics(self, state, params)
                return
            if path.startswith("/api/audio/"):
                _serve_audio_file(self, state, path[len("/api/audio/") :])
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    server = ThreadingHTTPServer((host, int(port)), TarbDashboardHandler)
    if state.lyrics_generator is not None:
        state.lyrics_generator.warmup_async()
    if state.whisper_transcriber is not None and state.whisper_transcriber.allow_prefetch:
        catalog_items = [
            (tid, audio_path_for_track(tid, state.audio_dir)) for tid in state.track_ids
        ]
        state.whisper_transcriber.start_catalog_prewarm(
            catalog_items,
            post_probe_handler=lambda tid, probe: _background_prepare_lyrics_if_idle(
                state, tid, probe
            ),
        )
    return server
