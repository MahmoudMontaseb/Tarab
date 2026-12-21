"""Full-catalog resumable SongDNA extraction and duplicate-recording audit."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import json
import sys

import numpy as np
import pandas as pd

from tarb.cache import FeatureCache
from tarb.dataset import FMA_CITATION, audio_path_for_track, load_fma_small_tracks
from tarb.features import ExtractionResult, extract_songdna, sha256_file
from tarb.schema import (
    EXPECTED_FEATURE_COUNT,
    ExtractionSettings,
    FEATURE_NAMES,
    SCHEMA_VERSION,
    build_schema_document,
)


def _worker_extract_one(
    payload: tuple[int, str, str, ExtractionSettings],
) -> tuple[int, ExtractionResult]:
    """Pure worker entry point: decode audio and compute 54 features."""
    track_id, path_str, file_hash, settings = payload
    extraction = extract_songdna(Path(path_str), settings=settings, audio_sha256=file_hash)
    return track_id, extraction


def _track_metadata(
    track_id: int,
    row: pd.Series,
    audio_path: Path,
    audio_dir: Path,
    extraction: ExtractionResult,
) -> dict[str, Any]:
    relpath = audio_path.resolve().relative_to(audio_dir.resolve()).as_posix()
    return {
        "track_id": int(track_id),
        "genre": str(row["genre"]),
        "title": str(row["title"]),
        "artist_id": None if pd.isna(row["artist_id"]) else int(row["artist_id"]),
        "artist_name": str(row["artist_name"]),
        "album_title": str(row["album_title"]),
        "license": str(row["license"]),
        "split": str(row["split"]),
        "audio_relpath": relpath,
        "audio_sha256": extraction.audio_sha256,
        "analyzed_duration_s": extraction.analyzed_duration_s,
        "source_sample_rate": extraction.source_sample_rate,
    }


def summarize_audio_duplicates(selected_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify exact-byte duplicate audio recordings using audio_sha256."""
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for rec in selected_records:
        sha = str(rec["audio_sha256"])
        by_hash.setdefault(sha, []).append(rec)

    duplicate_groups: list[dict[str, Any]] = []
    cross_split_hashes: list[str] = []
    within_split_hashes: list[str] = []
    extra_tracks = 0

    for sha in sorted(by_hash):
        members = sorted(by_hash[sha], key=lambda m: int(m["track_id"]))
        if len(members) <= 1:
            continue
        splits = sorted({str(m["split"]) for m in members})
        genres = sorted({str(m["genre"]) for m in members})
        is_cross_split = len(splits) > 1
        if is_cross_split:
            cross_split_hashes.append(sha)
        else:
            within_split_hashes.append(sha)
        extra_tracks += len(members) - 1
        duplicate_groups.append(
            {
                "audio_sha256": sha,
                "count": len(members),
                "cross_split": is_cross_split,
                "splits": splits,
                "genres": genres,
                "track_ids": [int(m["track_id"]) for m in members],
                "artist_ids": [m["artist_id"] for m in members],
            }
        )

    return {
        "total_accepted_tracks": len(selected_records),
        "unique_audio_hashes": len(by_hash),
        "duplicate_groups_count": len(duplicate_groups),
        "duplicate_extra_tracks_count": extra_tracks,
        "cross_split_duplicate_hashes_count": len(cross_split_hashes),
        "within_split_duplicate_hashes_count": len(within_split_hashes),
        "cross_split_duplicate_hashes": cross_split_hashes,
        "within_split_duplicate_hashes": within_split_hashes,
        "duplicate_groups": duplicate_groups,
    }


def _collect_cache_hits_and_misses(
    tracks_df: pd.DataFrame,
    audio_dir: Path,
    cache: FeatureCache,
    settings: ExtractionSettings,
) -> tuple[
    dict[int, tuple[ExtractionResult, bool]],
    list[tuple[int, str, str, ExtractionSettings]],
]:
    resolved: dict[int, tuple[ExtractionResult, bool]] = {}
    pending: list[tuple[int, str, str, ExtractionSettings]] = []

    for track_id in tracks_df.index.tolist():
        tid = int(track_id)
        mp3_path = audio_path_for_track(tid, audio_dir)
        if not mp3_path.is_file():
            resolved[tid] = (
                ExtractionResult(ok=False, audio_sha256="", reject_reason="file_not_found"),
                False,
            )
            continue
        try:
            file_hash = sha256_file(mp3_path)
        except OSError as exc:
            resolved[tid] = (
                ExtractionResult(
                    ok=False,
                    audio_sha256="",
                    reject_reason=f"read_error: {type(exc).__name__}: {exc}",
                ),
                False,
            )
            continue

        cached = cache.get(file_hash, settings)
        if cached is not None:
            resolved[tid] = (
                ExtractionResult(
                    ok=(cached.status == "ok"),
                    audio_sha256=cached.audio_sha256,
                    features=cached.features,
                    analyzed_duration_s=cached.analyzed_duration_s,
                    source_sample_rate=cached.source_sample_rate,
                    reject_reason=cached.reject_reason,
                ),
                True,
            )
        else:
            pending.append((tid, str(mp3_path), file_hash, settings))

    return resolved, pending


def _execute_pending_extractions(
    pending: list[tuple[int, str, str, ExtractionSettings]],
    cache: FeatureCache,
    settings: ExtractionSettings,
    workers: int,
    progress_every: int = 500,
) -> dict[int, tuple[ExtractionResult, bool]]:
    extracted: dict[int, tuple[ExtractionResult, bool]] = {}
    if not pending:
        return extracted

    # Deduplicate work if multiple tracks in the pending batch share identical audio_sha256.
    by_hash: dict[str, list[tuple[int, str, str, ExtractionSettings]]] = {}
    for job in pending:
        by_hash.setdefault(job[2], []).append(job)
    unique_jobs = [group[0] for group in by_hash.values()]

    done_count = 0
    total_unique = len(unique_jobs)

    if workers <= 1:
        for job in unique_jobs:
            tid, result = _worker_extract_one(job)
            cache.put(track_id=tid, extraction=result, settings=settings)
            for member_tid, _, _, _ in by_hash[job[2]]:
                extracted[member_tid] = (result, member_tid != tid)
            done_count += 1
            if done_count % progress_every == 0 or done_count == total_unique:
                print(
                    f"[catalog] extracted {done_count}/{total_unique} unique audio files",
                    file=sys.stderr,
                    flush=True,
                )
        return extracted

    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_to_hash = {pool.submit(_worker_extract_one, job): job[2] for job in unique_jobs}
        for future in as_completed(future_to_hash):
            file_hash = future_to_hash[future]
            tid, result = future.result()
            cache.put(track_id=tid, extraction=result, settings=settings)
            for member_tid, _, _, _ in by_hash[file_hash]:
                extracted[member_tid] = (result, member_tid != tid)
            done_count += 1
            if done_count % progress_every == 0 or done_count == total_unique:
                print(
                    f"[catalog] extracted {done_count}/{total_unique} unique audio files",
                    file=sys.stderr,
                    flush=True,
                )
    return extracted


def run_full_catalog_extraction(
    tracks_csv: Path,
    audio_dir: Path,
    cache_db: Path,
    output_dir: Path,
    settings: ExtractionSettings | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Extract all FMA-small tracks with crash-safe caching and duplicate audit."""
    if workers <= 0:
        raise ValueError("workers must be positive")

    cfg = settings or ExtractionSettings()
    tracks_df = load_fma_small_tracks(tracks_csv)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with FeatureCache(cache_db) as cache:
        resolved, pending = _collect_cache_hits_and_misses(tracks_df, audio_dir, cache, cfg)
        freshly_extracted = _execute_pending_extractions(pending, cache, cfg, workers=workers)
        resolved.update(freshly_extracted)

    selected_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    cache_stats = {
        "reused_ok": 0,
        "reused_rejected": 0,
        "extracted_ok": 0,
        "extracted_rejected": 0,
    }

    for tid in sorted(int(i) for i in tracks_df.index):
        row = tracks_df.loc[tid]
        mp3_path = audio_path_for_track(tid, audio_dir)
        extraction, cache_hit = resolved[tid]
        if extraction.ok and extraction.features is not None:
            cache_stats["reused_ok" if cache_hit else "extracted_ok"] += 1
            meta = _track_metadata(tid, row, mp3_path, audio_dir, extraction)
            selected_records.append(meta)
            feat_row: dict[str, Any] = {
                "track_id": tid,
                "genre": meta["genre"],
                "artist_id": meta["artist_id"],
                "split": meta["split"],
                "audio_sha256": extraction.audio_sha256,
                "analyzed_duration_s": extraction.analyzed_duration_s,
            }
            feat_row.update(extraction.as_feature_dict())
            feature_rows.append(feat_row)
        else:
            cache_stats["reused_rejected" if cache_hit else "extracted_rejected"] += 1
            rejected_records.append(
                {
                    "track_id": tid,
                    "genre": str(row["genre"]),
                    "artist_id": None if pd.isna(row["artist_id"]) else int(row["artist_id"]),
                    "split": str(row["split"]),
                    "audio_relpath": mp3_path.resolve().relative_to(audio_dir.resolve()).as_posix(),
                    "audio_sha256": extraction.audio_sha256,
                    "reason": extraction.reject_reason or "unknown_error",
                }
            )

    if not feature_rows:
        raise RuntimeError("No valid tracks were extracted")

    features_df = pd.DataFrame(feature_rows)
    ordered_cols = [
        "track_id",
        "genre",
        "artist_id",
        "split",
        "audio_sha256",
        "analyzed_duration_s",
        *FEATURE_NAMES,
    ]
    features_df = features_df[ordered_cols]
    raw_mat = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if raw_mat.shape[1] != EXPECTED_FEATURE_COUNT or not bool(np.all(np.isfinite(raw_mat))):
        raise RuntimeError("Catalog feature matrix failed 54-column finiteness check")

    genre_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for rec in selected_records:
        genre_counts[rec["genre"]] = genre_counts.get(rec["genre"], 0) + 1
        split_counts[rec["split"]] = split_counts.get(rec["split"], 0) + 1

    duplicates = summarize_audio_duplicates(selected_records)
    artifacts = {
        "manifest_json": str(out_dir / "catalog_manifest.json"),
        "features_csv": str(out_dir / "catalog_features.csv"),
        "rejected_json": str(out_dir / "rejected_tracks.json"),
        "schema_json": str(out_dir / "songdna_schema.json"),
    }

    features_df.to_csv(artifacts["features_csv"], index=False, float_format="%.17g")
    Path(artifacts["rejected_json"]).write_text(
        json.dumps(rejected_records, indent=2) + "\n", encoding="utf-8"
    )
    Path(artifacts["schema_json"]).write_text(
        json.dumps(build_schema_document(cfg), indent=2) + "\n", encoding="utf-8"
    )

    cache_summary = {
        **cache_stats,
        "total_reused": cache_stats["reused_ok"] + cache_stats["reused_rejected"],
        "total_extractions": cache_stats["extracted_ok"] + cache_stats["extracted_rejected"],
    }

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "settings_hash": cfg.settings_hash(),
        "settings": cfg.to_dict(),
        "total_attempted": len(tracks_df),
        "accepted_count": len(selected_records),
        "rejected_count": len(rejected_records),
        "genre_counts": dict(sorted(genre_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "duplicates": duplicates,
        "cache_stats": cache_summary,
        "artifacts": artifacts,
        "citation": FMA_CITATION,
        "selected_tracks": selected_records,
        "rejected_tracks": rejected_records,
    }
    Path(artifacts["manifest_json"]).write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "settings_hash": cfg.settings_hash(),
        "total_attempted": len(tracks_df),
        "accepted_count": len(selected_records),
        "rejected_count": len(rejected_records),
        "genre_counts": dict(sorted(genre_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "duplicates": {k: v for k, v in duplicates.items() if k != "duplicate_groups"},
        "cache_stats": cache_summary,
        "artifacts": artifacts,
    }
