"""Single CLI entry point for TARB workflows (Milestones 1-6)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tarb.analysis import run_acoustic_findings, run_acoustic_findings_v2
from tarb.cache import FeatureCache
from tarb.catalog import run_full_catalog_extraction
from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.dataset import (
    ALLOWED_METADATA_MEMBERS,
    FMA_CITATION,
    audio_path_for_track,
    build_stratified_candidate_queues,
    ensure_verified_archive,
    load_fma_small_tracks,
    safe_extract_zip,
    verify_existing_archive,
)
from tarb.evaluation import run_frozen_evaluation, run_frozen_evaluation_v2
from tarb.features import ExtractionResult, extract_songdna
from tarb.lyrics import (
    DEFAULT_LLAMA_CLI_PATH,
    DEFAULT_MODEL_PATH,
    DecodingSettings,
    OnDemandLyricsGenerator,
    generate_lyrics_batch,
)
from tarb.mert_v3 import V3_EMBEDDINGS_FILENAME
from tarb.whisper_lyrics import WhisperLyricsTranscriber
from tarb.retrieval import (
    AudioPreprocessor,
    CosineKNNIndex,
    ENHANCED_SHA256_FILENAME,
    NeighborResult,
)
from tarb.schema import (
    EXPECTED_FEATURE_COUNT,
    ExtractionSettings,
    FEATURE_NAMES,
    SCHEMA_VERSION,
    build_schema_document,
)
from tarb.tarab_eval import build_frozen_tarab_reference_sample, evaluate_lyrics_against_tarab


@dataclass(frozen=True)
class _PilotContext:
    """Shared read-only context for a pilot extraction run."""

    tracks_df: pd.DataFrame
    audio_dir: Path
    cache: FeatureCache
    settings: ExtractionSettings


@dataclass
class _PilotAccumulator:
    """Mutable state collected while running a pilot extraction pass."""

    selected_records: list[dict[str, Any]] = field(default_factory=list)
    rejected_records: list[dict[str, Any]] = field(default_factory=list)
    feature_rows: list[dict[str, Any]] = field(default_factory=list)
    reused_ok: int = 0
    reused_rejected: int = 0
    extracted_ok: int = 0
    extracted_rejected: int = 0

    def record_accepted(
        self,
        meta: dict[str, Any],
        extraction: ExtractionResult,
        cache_hit: bool,
    ) -> None:
        if cache_hit:
            self.reused_ok += 1
        else:
            self.extracted_ok += 1
        self.selected_records.append(meta)
        feat_row: dict[str, Any] = {
            "track_id": meta["track_id"],
            "genre": meta["genre"],
            "audio_sha256": extraction.audio_sha256,
            "analyzed_duration_s": extraction.analyzed_duration_s,
        }
        feat_row.update(extraction.as_feature_dict())
        self.feature_rows.append(feat_row)

    def record_rejected(
        self,
        track_id: int,
        genre: str,
        extraction: ExtractionResult,
        cache_hit: bool,
    ) -> None:
        if cache_hit:
            self.reused_rejected += 1
        else:
            self.extracted_rejected += 1
        self.rejected_records.append(
            {
                "track_id": track_id,
                "genre": genre,
                "audio_sha256": extraction.audio_sha256,
                "reason": extraction.reject_reason or "unknown_error",
            }
        )

    def cache_stats(self) -> dict[str, int]:
        return {
            "reused_ok": self.reused_ok,
            "reused_rejected": self.reused_rejected,
            "extracted_ok": self.extracted_ok,
            "extracted_rejected": self.extracted_rejected,
            "total_reused": self.reused_ok + self.reused_rejected,
            "total_extractions": self.extracted_ok + self.extracted_rejected,
        }


def _settings_from_args(args: argparse.Namespace) -> ExtractionSettings:
    return ExtractionSettings(
        sample_rate=args.sample_rate,
        excerpt_duration_s=args.excerpt_duration,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
    )


def _cmd_schema(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    doc = build_schema_document(settings)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "schema_version": doc["schema_version"],
                "feature_count": doc["feature_count"],
                "settings_hash": doc["settings_hash"],
                "output": str(args.output) if args.output else None,
            },
            indent=2,
        )
    )
    return 0


def _resolve_fma_archive(
    archive_name: str, archives_dir: Path, no_download: bool
) -> tuple[Path, str, bool]:
    if no_download:
        archive_path, sha1 = verify_existing_archive(archive_name, archives_dir)
        return archive_path, sha1, True
    return ensure_verified_archive(archive_name, archives_dir)


def _cmd_setup_fma(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    archives_dir = data_dir / "archives"

    meta_zip, meta_sha1, meta_reused = _resolve_fma_archive(
        "fma_metadata.zip", archives_dir, args.no_download
    )
    small_zip, small_sha1, small_reused = _resolve_fma_archive(
        "fma_small.zip", archives_dir, args.no_download
    )

    meta_stats = safe_extract_zip(
        meta_zip, dest_dir=data_dir, allowed_members=ALLOWED_METADATA_MEMBERS
    )
    audio_stats = safe_extract_zip(small_zip, dest_dir=data_dir)

    summary = {
        "data_dir": str(data_dir.resolve()),
        "fma_metadata": {
            "archive": str(meta_zip),
            "sha1": meta_sha1,
            "reused_archive": meta_reused,
            **meta_stats,
        },
        "fma_small": {
            "archive": str(small_zip),
            "sha1": small_sha1,
            "reused_archive": small_reused,
            **audio_stats,
        },
        "citation": FMA_CITATION,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _pilot_row_metadata(
    track_id: int, track_row: pd.Series, audio_path: Path, audio_dir: Path
) -> dict[str, Any]:
    relpath = audio_path.resolve().relative_to(audio_dir.resolve()).as_posix()
    return {
        "track_id": int(track_id),
        "genre": str(track_row["genre"]),
        "title": str(track_row["title"]),
        "artist_id": None if pd.isna(track_row["artist_id"]) else int(track_row["artist_id"]),
        "artist_name": str(track_row["artist_name"]),
        "album_title": str(track_row["album_title"]),
        "license": str(track_row["license"]),
        "split": str(track_row["split"]),
        "audio_relpath": relpath,
    }


def _evaluate_pilot_track(
    ctx: _PilotContext, track_id: int
) -> tuple[ExtractionResult, bool, dict[str, Any]]:
    track_row = ctx.tracks_df.loc[track_id]
    mp3_path = audio_path_for_track(track_id, ctx.audio_dir)
    extraction, cache_hit = ctx.cache.get_or_extract(track_id, mp3_path, ctx.settings)
    meta = _pilot_row_metadata(track_id, track_row, mp3_path, ctx.audio_dir)
    meta["audio_sha256"] = extraction.audio_sha256
    meta["analyzed_duration_s"] = extraction.analyzed_duration_s
    meta["source_sample_rate"] = extraction.source_sample_rate
    return extraction, cache_hit, meta


def _collect_from_manifest(ctx: _PilotContext, manifest_path: Path) -> _PilotAccumulator:
    acc = _PilotAccumulator()
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixed_ids = [int(entry["track_id"]) for entry in manifest_payload["selected_tracks"]]
    if len(fixed_ids) != len(set(fixed_ids)):
        raise ValueError("Input manifest contains duplicate track_id entries")

    for tid in fixed_ids:
        if tid not in ctx.tracks_df.index:
            acc.rejected_records.append(
                {"track_id": tid, "genre": "", "reason": "track_id_not_in_tracks_csv"}
            )
            continue
        extraction, cache_hit, meta = _evaluate_pilot_track(ctx, tid)
        if extraction.ok and extraction.features is not None:
            acc.record_accepted(meta, extraction, cache_hit)
        else:
            acc.record_rejected(tid, meta["genre"], extraction, cache_hit)
    return acc


def _collect_stratified_pilot(
    ctx: _PilotContext, seed: int, per_genre: int
) -> _PilotAccumulator:
    acc = _PilotAccumulator()
    queues = build_stratified_candidate_queues(ctx.tracks_df, seed=seed)
    for genre, candidates in queues.items():
        accepted_for_genre = 0
        for tid in candidates:
            if accepted_for_genre >= per_genre:
                break
            extraction, cache_hit, meta = _evaluate_pilot_track(ctx, tid)
            if extraction.ok and extraction.features is not None:
                acc.record_accepted(meta, extraction, cache_hit)
                accepted_for_genre += 1
            else:
                acc.record_rejected(tid, genre, extraction, cache_hit)
        if accepted_for_genre < per_genre:
            raise RuntimeError(
                f"Only found {accepted_for_genre}/{per_genre} valid tracks for genre {genre!r}"
            )
    return acc


def _write_pilot_artifacts(
    acc: _PilotAccumulator,
    output_dir: Path,
    settings: ExtractionSettings,
    args: argparse.Namespace,
) -> dict[str, Any]:
    features_df = pd.DataFrame(acc.feature_rows)
    ordered_cols = ["track_id", "genre", "audio_sha256", "analyzed_duration_s", *FEATURE_NAMES]
    features_df = features_df[ordered_cols]

    raw_matrix = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if raw_matrix.shape[1] != EXPECTED_FEATURE_COUNT or not bool(np.all(np.isfinite(raw_matrix))):
        raise RuntimeError("Extracted feature matrix failed 54-column finiteness check")

    preprocessor = AudioPreprocessor(feature_names=FEATURE_NAMES)
    preprocessor.fit(raw_matrix)
    preprocessed_matrix = preprocessor.transform(raw_matrix)

    artifacts = {
        "manifest_json": str(output_dir / "pilot_manifest.json"),
        "features_csv": str(output_dir / "pilot_features.csv"),
        "preprocessed_csv": str(output_dir / "pilot_preprocessed.csv"),
        "scaler_json": str(output_dir / "pilot_scaler.json"),
        "schema_json": str(output_dir / "songdna_schema.json"),
    }

    features_df.to_csv(artifacts["features_csv"], index=False, float_format="%.17g")
    preprocessed_df = pd.DataFrame(preprocessed_matrix, columns=list(FEATURE_NAMES))
    preprocessed_df.insert(0, "track_id", features_df["track_id"].to_numpy(dtype=int))
    preprocessed_df.to_csv(artifacts["preprocessed_csv"], index=False, float_format="%.17g")

    preprocessor.save(Path(artifacts["scaler_json"]))
    Path(artifacts["schema_json"]).write_text(
        json.dumps(build_schema_document(settings), indent=2) + "\n",
        encoding="utf-8",
    )

    genre_counts: dict[str, int] = {}
    for rec in acc.selected_records:
        genre_counts[rec["genre"]] = genre_counts.get(rec["genre"], 0) + 1

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "settings_hash": settings.settings_hash(),
        "settings": settings.to_dict(),
        "seed": args.seed if not args.manifest else None,
        "per_genre": args.per_genre if not args.manifest else None,
        "source_manifest": str(args.manifest) if args.manifest else None,
        "accepted_count": len(acc.selected_records),
        "rejected_count": len(acc.rejected_records),
        "genre_counts": dict(sorted(genre_counts.items())),
        "cache_stats": acc.cache_stats(),
        "artifacts": artifacts,
        "citation": FMA_CITATION,
        "selected_tracks": acc.selected_records,
        "rejected_tracks": acc.rejected_records,
    }
    Path(artifacts["manifest_json"]).write_text(
        json.dumps(manifest_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_payload


def _cmd_pilot(args: argparse.Namespace) -> int:
    if not args.manifest and args.per_genre <= 0:
        raise ValueError("--per-genre must be positive")

    settings = _settings_from_args(args)
    tracks_df = load_fma_small_tracks(Path(args.tracks_csv))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with FeatureCache(Path(args.cache_db)) as cache:
        ctx = _PilotContext(
            tracks_df=tracks_df,
            audio_dir=Path(args.audio_dir),
            cache=cache,
            settings=settings,
        )
        if args.manifest:
            acc = _collect_from_manifest(ctx, Path(args.manifest))
        else:
            acc = _collect_stratified_pilot(ctx, seed=args.seed, per_genre=args.per_genre)

    if not acc.feature_rows:
        raise RuntimeError("No valid tracks were extracted")

    manifest_payload = _write_pilot_artifacts(acc, output_dir, settings, args)
    print(
        json.dumps(
            {
                "status": "ok",
                "schema_version": SCHEMA_VERSION,
                "settings_hash": settings.settings_hash(),
                "accepted_count": manifest_payload["accepted_count"],
                "rejected_count": manifest_payload["rejected_count"],
                "genre_counts": manifest_payload["genre_counts"],
                "cache_stats": manifest_payload["cache_stats"],
                "artifacts": manifest_payload["artifacts"],
            },
            indent=2,
        )
    )
    return 0


def _load_manifest_metadata(
    manifest_path: Path | None,
) -> tuple[dict[int, dict[str, Any]], str | None]:
    if manifest_path is None:
        return {}, None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta_by_id = {
        int(rec["track_id"]): rec for rec in manifest.get("selected_tracks", [])
    }
    return meta_by_id, manifest.get("settings_hash")


def _query_audio_file(
    args: argparse.Namespace,
    index: CosineKNNIndex,
    manifest_settings_hash: str | None,
) -> tuple[list[NeighborResult], dict[str, Any]]:
    if not args.scaler_json:
        raise ValueError("--scaler-json is required when querying with --audio-file")
    settings = _settings_from_args(args)
    if manifest_settings_hash is not None and manifest_settings_hash != settings.settings_hash():
        raise ValueError(
            "Query extraction settings do not match catalog manifest settings_hash"
        )
    extraction = extract_songdna(Path(args.audio_file), settings=settings)
    if not extraction.ok or extraction.features is None:
        raise RuntimeError(f"Query audio rejected: {extraction.reject_reason}")
    preprocessor = AudioPreprocessor.load(
        Path(args.scaler_json), expected_feature_names=FEATURE_NAMES
    )
    raw_vec = np.asarray(extraction.features, dtype=np.float64).reshape(1, -1)
    proc_vec = preprocessor.transform(raw_vec)[0]
    neighbors = index.query_by_vector(query_vector=proc_vec, k=args.k)
    query_summary = {
        "mode": "audio_only_file",
        "audio_file": str(args.audio_file),
        "audio_sha256": extraction.audio_sha256,
        "analyzed_duration_s": extraction.analyzed_duration_s,
    }
    return neighbors, query_summary


def _format_neighbor_rows(
    neighbors: Sequence[NeighborResult], meta_by_id: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for rank, neighbor in enumerate(neighbors, start=1):
        entry = {"rank": rank, **asdict(neighbor)}
        meta = meta_by_id.get(neighbor.track_id)
        if meta is not None:
            entry["genre"] = meta.get("genre")
            entry["title"] = meta.get("title")
            entry["artist_name"] = meta.get("artist_name")
            entry["license"] = meta.get("license")
        rows.append(entry)
    return rows


def _cmd_query(args: argparse.Namespace) -> int:
    if (args.track_id is None) == (args.audio_file is None):
        raise ValueError("Specify exactly one of --track-id or --audio-file")

    preprocessed_df = pd.read_csv(args.preprocessed_csv)
    if list(preprocessed_df.columns) != ["track_id", *FEATURE_NAMES]:
        raise ValueError("preprocessed_csv columns do not match expected schema order")

    track_ids = [int(tid) for tid in preprocessed_df["track_id"].tolist()]
    vectors = preprocessed_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    index = CosineKNNIndex(track_ids=track_ids, vectors=vectors)
    meta_by_id, manifest_settings_hash = _load_manifest_metadata(args.manifest)

    if args.track_id is not None:
        query_id = int(args.track_id)
        neighbors = index.query_by_id(track_id=query_id, k=args.k)
        query_summary: dict[str, Any] = {
            "mode": "catalog_track_id",
            "query_track_id": query_id,
            "metadata": meta_by_id.get(query_id),
        }
    else:
        neighbors, query_summary = _query_audio_file(args, index, manifest_settings_hash)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "k": args.k,
        "tie_rule": "cosine_distance ASC, track_id ASC",
        "query": query_summary,
        "neighbors": _format_neighbor_rows(neighbors, meta_by_id),
    }
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_catalog(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    summary = run_full_catalog_extraction(
        tracks_csv=Path(args.tracks_csv),
        audio_dir=Path(args.audio_dir),
        cache_db=Path(args.cache_db),
        output_dir=Path(args.output_dir),
        settings=settings,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    payload = run_frozen_evaluation(
        catalog_features_csv=Path(args.catalog_features_csv),
        output_dir=Path(args.output_dir),
        k=args.k,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "protocol_version": payload["protocol_version"],
                "split_counts_after_deduplication": payload["split_counts_after_deduplication"],
                "duplicate_handling": {
                    k: v
                    for k, v in payload["duplicate_handling"].items()
                    if not k.endswith("_ids")
                },
                "selected_fusion_weight": payload["validation_tuning"]["selected_fusion_weight"],
                "test_primary_models": {
                    name: info["query_bootstrap_95ci"]
                    for name, info in payload["test_evaluation_primary"]["models"].items()
                },
                "test_primary_paired_diffs": {
                    name: info["query_bootstrap_95ci"]
                    for name, info in payload["test_evaluation_primary"]["paired_differences"].items()
                },
                "artifacts": payload["artifacts"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    payload = run_acoustic_findings(
        catalog_features_csv=Path(args.catalog_features_csv),
        dev_scaler_json=Path(args.dev_scaler_json),
        tracks_csv=Path(args.tracks_csv),
        output_dir=Path(args.output_dir),
        compactness_resamples=args.compactness_resamples,
        spearman_resamples=args.spearman_resamples,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "compactness_top_to_bottom": [
                    (r["compactness_rank_cosine"], r["genre"], round(r["mean_cosine_dist_to_centroid"], 4))
                    for r in payload["compactness"]["ranking_all_dedup"]
                ],
                "electronic_hiphop_test": payload["compactness"]["electronic_hiphop_test"],
                "popularity_correlations": {
                    "tempo_bpm_vs_listens": payload["popularity_correlations"]["tempo_bpm_vs_listens"],
                    "spectral_centroid_mean_vs_listens": payload["popularity_correlations"][
                        "spectral_centroid_mean_vs_listens"
                    ],
                },
                "output_json": payload["output_json"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate_v2(args: argparse.Namespace) -> int:
    payload = run_frozen_evaluation_v2(
        catalog_features_csv=Path(args.catalog_features_csv),
        output_dir=Path(args.output_dir),
        catalog_manifest_json=Path(args.catalog_manifest) if args.catalog_manifest else None,
        k=args.k,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "protocol_version": payload["protocol_version"],
                "selected_svm_c": payload["validation_tuning"]["selected_svm_c"],
                "selected_alpha": payload["validation_tuning"]["selected_alpha"],
                "selected_val_genre_agreement_at_10": payload["validation_tuning"][
                    "selected_val_genre_agreement_at_10"
                ],
                "test_primary_models": {
                    name: info["artist_clustered_bootstrap_95ci"]
                    for name, info in payload["test_evaluation_primary"]["models"].items()
                },
                "test_primary_paired_diffs": {
                    name: info["artist_clustered_bootstrap_95ci"]
                    for name, info in payload["test_evaluation_primary"][
                        "paired_differences"
                    ].items()
                },
                "artifacts": payload["artifacts"],
            },
            indent=2,
        )
    )
    return 0


def _cmd_analyze_v2(args: argparse.Namespace) -> int:
    payload = run_acoustic_findings_v2(
        catalog_features_csv=Path(args.catalog_features_csv),
        dev_scaler_json=Path(args.dev_scaler_json),
        tracks_csv=Path(args.tracks_csv),
        output_dir=Path(args.output_dir),
        local_k=args.local_k,
        ridge_alpha=args.ridge_alpha,
        compactness_resamples=args.compactness_resamples,
        spearman_resamples=args.spearman_resamples,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "protocol_version": payload["protocol_version"],
                "compactness_global_vs_local": [
                    {
                        "genre": r["genre"],
                        "rank_global_centroid": r["compactness_rank_cosine"],
                        "mean_global_centroid": round(r["mean_cosine_dist_to_centroid"], 4),
                        "rank_local_10nn": r["compactness_rank_local_10nn"],
                        "mean_local_10nn": round(r["mean_local_10nn_cosine_dist"], 4),
                    }
                    for r in payload["compactness"]["ranking_all_dedup"]
                ],
                "ridge_test_r2": payload["popularity_analysis"][
                    "multivariate_ridge_log1p_listens"
                ]["test_r2"],
                "output_json": payload["output_json"],
            },
            indent=2,
        )
    )
    return 0


def _default_data_root() -> Path:
    env_dir = os.environ.get("TARB_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    repo_root = Path(__file__).resolve().parent.parent
    workspace_data = repo_root.parent / "data"
    if workspace_data.is_dir():
        return workspace_data
    return repo_root / "demo_data"


def _cmd_serve(args: argparse.Namespace) -> int:
    data_root = _default_data_root()
    fusion_weight = args.fusion_weight
    if fusion_weight is None and args.eval_results_json and Path(args.eval_results_json).is_file():
        eval_doc = json.loads(Path(args.eval_results_json).read_text(encoding="utf-8"))
        fusion_weight = float(eval_doc["validation_tuning"]["selected_fusion_weight"])
    if fusion_weight is None:
        fusion_weight = 1.0

    manifest_doc = json.loads(Path(args.catalog_manifest).read_text(encoding="utf-8"))
    settings_hash = manifest_doc.get("settings_hash") or ExtractionSettings().settings_hash()

    lyrics_generator = OnDemandLyricsGenerator(
        model_path=Path(args.model_path),
        llama_cli_path=Path(args.llama_cli),
        cache_dir=Path(args.lyrics_cache_dir),
        songdna_settings_hash=settings_hash,
        timeout_seconds=args.generation_timeout,
    )

    v2_model_dir: Path | None = args.v2_model_dir
    if v2_model_dir is None:
        for candidate in (data_root / "eval_v2", Path(__file__).resolve().parent.parent / "demo_data" / "eval_v2"):
            if (candidate / ENHANCED_SHA256_FILENAME).is_file():
                v2_model_dir = candidate
                break

    v3_model_dir: Path | None = args.v3_model_dir
    if v3_model_dir is None:
        for candidate in (
            Path("models_v3"),
            Path(__file__).resolve().parent.parent / "models_v3",
        ):
            if (candidate / V3_EMBEDDINGS_FILENAME).is_file():
                v3_model_dir = candidate
                break

    whisper_dir: Path | None = args.whisper_model_dir
    if whisper_dir is None:
        for candidate in (
            data_root / "models" / "faster-whisper-small",
            Path(__file__).resolve().parent.parent / "models" / "faster-whisper-small",
        ):
            if (candidate / "model.bin").is_file():
                whisper_dir = candidate
                break

    whisper_transcriber = WhisperLyricsTranscriber(
        model_dir=whisper_dir or (data_root / "models" / "faster-whisper-small"),
        cache_dir=Path(args.lyrics_cache_dir),
        allow_prefetch=whisper_dir is not None,
    )

    state = load_dashboard_state(
        catalog_manifest_json=Path(args.catalog_manifest),
        catalog_features_csv=Path(args.catalog_features_csv),
        dev_scaler_json=Path(args.dev_scaler_json),
        audio_dir=Path(args.audio_dir),
        fusion_weight=fusion_weight,
        lyrics_generator=lyrics_generator,
        v2_model_dir=v2_model_dir,
        v3_model_dir=v3_model_dir,
        whisper_transcriber=whisper_transcriber,
    )
    server = create_dashboard_server(state, host=args.host, port=args.port)
    if whisper_transcriber is not None:
        whisper_transcriber.warmup_async()
    bound_port = server.server_address[1]
    print(
        json.dumps(
            {
                "status": "listening",
                "url": f"http://{args.host}:{bound_port}/",
                "tracks": len(state.track_ids),
                "fusion_weight": state.fusion_weight,
                "v2_model_ready": state.cold_start_index is not None,
                "v2_model_dir": str(v2_model_dir) if v2_model_dir else None,
                "v3_model_ready": state.v3_model_ready,
                "v3_model_dir": str(v3_model_dir) if v3_model_dir else None,
                "whisper_ready": state.whisper_ready,
                "whisper_model_dir": str(whisper_dir) if whisper_dir else None,
                "lyrics_generator_ready": lyrics_generator.is_ready,
                "lyrics_cache_dir": str(Path(args.lyrics_cache_dir)),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        lyrics_generator.close()
        if whisper_transcriber is not None:
            whisper_transcriber.close()
    return 0


def _cmd_generate_lyrics(args: argparse.Namespace) -> int:
    track_ids = [int(t.strip()) for t in args.track_ids.split(",") if t.strip()]
    if not track_ids:
        raise ValueError("Provide at least one track ID via --track-ids")
    decoding = DecodingSettings(
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens,
        threads=args.threads,
        seed=args.seed,
    )
    summary = generate_lyrics_batch(
        catalog_features_csv=Path(args.catalog_features_csv),
        track_ids=track_ids,
        model_path=Path(args.model_path),
        llama_cli_path=Path(args.llama_cli),
        output_dir=Path(args.output_dir),
        decoding=decoding,
        include_unconditioned_ab=not args.conditioned_only,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval_tarab(args: argparse.Namespace) -> int:
    ref_path = Path(args.reference_sample_json)
    if args.tarab_csv and not ref_path.is_file():
        build_frozen_tarab_reference_sample(
            tarab_csv=Path(args.tarab_csv),
            output_json=ref_path,
            sample_size=args.sample_size,
            seed=args.seed,
        )
    result = evaluate_lyrics_against_tarab(
        generated_lyrics_json=Path(args.generated_lyrics_json),
        frozen_reference_json=ref_path,
        output_json=Path(args.output_json),
        min_phrase_words=args.min_phrase_words,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "denominators": result["reference_corpus"]["denominators"],
                "structure_comparison": result["structure_comparison"],
                "flagged_matches_count": result["long_phrase_overlap_flags"]["flagged_matches_count"],
                "output_json": str(args.output_json),
            },
            indent=2,
        )
    )
    return 0


def _add_extraction_setting_args(parser: argparse.ArgumentParser) -> None:
    defaults = ExtractionSettings()
    parser.add_argument("--sample-rate", type=int, default=defaults.sample_rate)
    parser.add_argument("--excerpt-duration", type=float, default=defaults.excerpt_duration_s)
    parser.add_argument("--n-fft", type=int, default=defaults.n_fft)
    parser.add_argument("--hop-length", type=int, default=defaults.hop_length)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tarb",
        description="TARB: Offline 54-feature SongDNA extraction and exact cosine KNN retrieval.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_schema = sub.add_parser("schema", help="Export frozen SongDNA v1 54-feature specification.")
    _add_extraction_setting_args(p_schema)
    p_schema.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    p_schema.set_defaults(func=_cmd_schema)

    p_setup = sub.add_parser(
        "setup-fma", help="Verify/download and safely extract FMA-small & metadata."
    )
    p_setup.add_argument("--data-dir", type=Path, required=True, help="Root directory for FMA data.")
    p_setup.add_argument(
        "--no-download",
        action="store_true",
        help="Require already-downloaded verified archives; fail instead of downloading.",
    )
    p_setup.set_defaults(func=_cmd_setup_fma)

    p_pilot = sub.add_parser(
        "pilot", help="Run stratified FMA-small pilot extraction with resumable cache."
    )
    p_pilot.add_argument("--tracks-csv", type=Path, required=True)
    p_pilot.add_argument("--audio-dir", type=Path, required=True)
    p_pilot.add_argument("--cache-db", type=Path, required=True)
    p_pilot.add_argument("--output-dir", type=Path, required=True)
    p_pilot.add_argument("--seed", type=int, default=20261231)
    p_pilot.add_argument("--per-genre", type=int, default=4)
    p_pilot.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional existing pilot_manifest.json to re-run on the exact same track IDs.",
    )
    _add_extraction_setting_args(p_pilot)
    p_pilot.set_defaults(func=_cmd_pilot)

    p_catalog = sub.add_parser(
        "catalog", help="Run full FMA-small catalog extraction with resumable cache and duplicate audit."
    )
    p_catalog.add_argument("--tracks-csv", type=Path, required=True)
    p_catalog.add_argument("--audio-dir", type=Path, required=True)
    p_catalog.add_argument("--cache-db", type=Path, required=True)
    p_catalog.add_argument("--output-dir", type=Path, required=True)
    p_catalog.add_argument("--workers", type=int, default=1)
    _add_extraction_setting_args(p_catalog)
    p_catalog.set_defaults(func=_cmd_catalog)

    p_eval = sub.add_parser(
        "evaluate", help="Run Milestone 2 frozen artist-disjoint fair retrieval evaluation."
    )
    p_eval.add_argument("--catalog-features-csv", type=Path, required=True)
    p_eval.add_argument("--output-dir", type=Path, required=True)
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument("--bootstrap-resamples", type=int, default=10000)
    p_eval.add_argument("--seed", type=int, default=20261231)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_eval_v2 = sub.add_parser(
        "evaluate-v2",
        help="Run eval_protocol_v2 cold-start enhanced SongDNA KNN evaluation.",
    )
    p_eval_v2.add_argument("--catalog-features-csv", type=Path, required=True)
    p_eval_v2.add_argument("--output-dir", type=Path, required=True)
    p_eval_v2.add_argument("--catalog-manifest", type=Path, default=None)
    p_eval_v2.add_argument("--k", type=int, default=10)
    p_eval_v2.add_argument("--bootstrap-resamples", type=int, default=10000)
    p_eval_v2.add_argument("--seed", type=int, default=20261231)
    p_eval_v2.set_defaults(func=_cmd_evaluate_v2)

    p_analyze = sub.add_parser(
        "analyze", help="Run Milestone 3 acoustic compactness and popularity correlation analysis."
    )
    p_analyze.add_argument("--catalog-features-csv", type=Path, required=True)
    p_analyze.add_argument("--dev-scaler-json", type=Path, required=True)
    p_analyze.add_argument("--tracks-csv", type=Path, required=True)
    p_analyze.add_argument("--output-dir", type=Path, required=True)
    p_analyze.add_argument("--compactness-resamples", type=int, default=10000)
    p_analyze.add_argument("--spearman-resamples", type=int, default=10000)
    p_analyze.add_argument("--seed", type=int, default=20261231)
    p_analyze.set_defaults(func=_cmd_analyze)

    p_analyze_v2 = sub.add_parser(
        "analyze-v2",
        help="Run v2 Global vs Local 10-NN compactness and multivariate log1p(listens) analysis.",
    )
    p_analyze_v2.add_argument("--catalog-features-csv", type=Path, required=True)
    p_analyze_v2.add_argument("--dev-scaler-json", type=Path, required=True)
    p_analyze_v2.add_argument("--tracks-csv", type=Path, required=True)
    p_analyze_v2.add_argument("--output-dir", type=Path, required=True)
    p_analyze_v2.add_argument("--local-k", type=int, default=10)
    p_analyze_v2.add_argument("--ridge-alpha", type=float, default=10.0)
    p_analyze_v2.add_argument("--compactness-resamples", type=int, default=10000)
    p_analyze_v2.add_argument("--spearman-resamples", type=int, default=10000)
    p_analyze_v2.add_argument("--seed", type=int, default=20261231)
    p_analyze_v2.set_defaults(func=_cmd_analyze_v2)

    p_serve = sub.add_parser("serve", help="Run the offline localhost dashboard (127.0.0.1).")
    p_serve.add_argument("--catalog-manifest", type=Path, required=True)
    p_serve.add_argument("--catalog-features-csv", type=Path, required=True)
    p_serve.add_argument("--dev-scaler-json", type=Path, required=True)
    p_serve.add_argument("--audio-dir", type=Path, required=True)
    p_serve.add_argument("--eval-results-json", type=Path, default=None)
    p_serve.add_argument("--fusion-weight", type=float, default=None)
    p_serve.add_argument(
        "--v2-model-dir",
        type=Path,
        default=None,
        help="Optional directory with SHA-verified enhanced_retriever_dev artifacts (defaults to ../data/eval_v2 when present).",
    )
    p_serve.add_argument(
        "--v3-model-dir",
        type=Path,
        default=None,
        help="Optional directory with MERT v3 artifacts (defaults to ./models_v3 when present).",
    )
    p_serve.add_argument(
        "--whisper-model-dir",
        type=Path,
        default=None,
        help="Optional directory with offline faster-whisper model (defaults to ../data/models/faster-whisper-small when present).",
    )
    p_serve.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p_serve.add_argument("--llama-cli", type=Path, default=DEFAULT_LLAMA_CLI_PATH)
    p_serve.add_argument(
        "--lyrics-cache-dir",
        type=Path,
        default=_default_data_root() / "lyrics_cache",
    )
    p_serve.add_argument("--generation-timeout", type=float, default=180.0)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=_cmd_serve)

    p_lyrics = sub.add_parser(
        "generate-lyrics",
        help="Generate offline Arabic lyrics conditioned on SongDNA (plus blinded A/B controls).",
    )
    p_lyrics.add_argument("--catalog-features-csv", type=Path, required=True)
    p_lyrics.add_argument("--track-ids", type=str, required=True, help="Comma-separated track IDs.")
    p_lyrics.add_argument("--model-path", type=Path, required=True, help="Local GGUF model path.")
    p_lyrics.add_argument("--llama-cli", type=Path, required=True, help="Local llama-cli.exe path.")
    p_lyrics.add_argument("--output-dir", type=Path, required=True)
    p_lyrics.add_argument("--temperature", type=float, default=0.75)
    p_lyrics.add_argument("--top-p", type=float, default=0.90)
    p_lyrics.add_argument("--repetition-penalty", type=float, default=1.12)
    p_lyrics.add_argument("--max-new-tokens", type=int, default=200)
    p_lyrics.add_argument("--threads", type=int, default=6)
    p_lyrics.add_argument("--seed", type=int, default=20261231)
    p_lyrics.add_argument("--conditioned-only", action="store_true")
    p_lyrics.set_defaults(func=_cmd_generate_lyrics)

    p_tarab = sub.add_parser(
        "eval-tarab",
        help="Freeze a reproducible drelhaj/Tarab reference sample and evaluate generated lyrics.",
    )
    p_tarab.add_argument("--tarab-csv", type=Path, default=None)
    p_tarab.add_argument("--reference-sample-json", type=Path, required=True)
    p_tarab.add_argument("--generated-lyrics-json", type=Path, required=True)
    p_tarab.add_argument("--output-json", type=Path, required=True)
    p_tarab.add_argument("--sample-size", type=int, default=500)
    p_tarab.add_argument("--min-phrase-words", type=int, default=5)
    p_tarab.add_argument("--seed", type=int, default=20261231)
    p_tarab.set_defaults(func=_cmd_eval_tarab)

    p_query = sub.add_parser("query", help="Run exact cosine KNN retrieval.")
    p_query.add_argument("--preprocessed-csv", type=Path, required=True)
    p_query.add_argument("--manifest", type=Path, default=None)
    p_query.add_argument("--scaler-json", type=Path, default=None)
    p_query.add_argument("--track-id", type=int, default=None)
    p_query.add_argument("--audio-file", type=Path, default=None)
    p_query.add_argument("--k", type=int, default=5)
    p_query.add_argument("--output-json", type=Path, default=None)
    _add_extraction_setting_args(p_query)
    p_query.set_defaults(func=_cmd_query)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
