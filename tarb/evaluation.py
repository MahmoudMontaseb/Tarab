"""Frozen Milestone 2 fair evaluation protocol for TARB retrieval models.

Evaluates audio-only, genre-only, and audio+genre exact cosine KNN on identical
queries and candidate pools, enforcing strict artist-disjoint splits, exact-byte
duplicate exclusion via audio_sha256, development-only scaler fitting, and
validation-only fusion weight tuning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import json

import numpy as np
import pandas as pd

from tarb.retrieval import AudioPreprocessor, CosineKNNIndex, EnhancedAudioRetriever
from tarb.schema import FEATURE_NAMES, SCHEMA_VERSION


DEFAULT_FUSION_WEIGHT_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
DEFAULT_V2_SVM_C_GRID: tuple[float, ...] = (1.0, 3.0)
DEFAULT_V2_ALPHA_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)
DEFAULT_V2_CATALOG_FUSED_WEIGHTS: tuple[float, ...] = (0.5, 1.0, 2.0)


def encode_genre_onehot(
    genres: Sequence[str], genre_order: Sequence[str]
) -> np.ndarray:
    """Encode top-genre labels as an aligned float64 one-hot matrix."""
    genre_to_col = {g: idx for idx, g in enumerate(genre_order)}
    mat = np.zeros((len(genres), len(genre_order)), dtype=np.float64)
    for row_idx, genre in enumerate(genres):
        col_idx = genre_to_col.get(str(genre))
        if col_idx is None:
            raise ValueError(f"Unknown genre {genre!r}; expected one of {list(genre_order)}")
        mat[row_idx, col_idx] = 1.0
    return mat


def build_fused_vectors(
    audio_scaled: np.ndarray,
    genre_onehot: np.ndarray,
    fusion_weight: float,
) -> np.ndarray:
    """Concatenate standardized 54-D audio vectors with weighted one-hot genre vectors."""
    if fusion_weight < 0.0 or not np.isfinite(fusion_weight):
        raise ValueError(f"fusion_weight must be finite and non-negative, got {fusion_weight}")
    return np.hstack([audio_scaled, float(fusion_weight) * genre_onehot])


def assert_artist_disjoint_splits(catalog_df: pd.DataFrame) -> dict[str, int]:
    """Assert zero artist_id overlap across training, validation, and test splits."""
    if catalog_df["artist_id"].isna().any():
        raise ValueError("Catalog contains tracks with missing artist_id")
    splits = ("training", "validation", "test")
    unknown_splits = sorted(set(catalog_df["split"].astype(str).unique()) - set(splits))
    if unknown_splits:
        raise ValueError(f"Unexpected split labels in catalog: {unknown_splits}")
    artists_by_split: dict[str, set[int]] = {}
    for split_name in splits:
        subset = catalog_df[catalog_df["split"] == split_name]
        artists_by_split[split_name] = {int(a) for a in subset["artist_id"].tolist()}

    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = artists_by_split[a] & artists_by_split[b]
            if overlap:
                raise ValueError(
                    f"Artist leakage detected between {a} and {b}: "
                    f"{len(overlap)} overlapping artists (sample: {sorted(overlap)[:5]})"
                )
    return {s: len(artists_by_split[s]) for s in splits}


def deduplicate_for_evaluation(
    catalog_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude exact-byte duplicate recordings across splits and retain canonical IDs within splits."""
    if catalog_df["audio_sha256"].isna().any() or (
        catalog_df["audio_sha256"].astype(str).str.strip() == ""
    ).any():
        raise ValueError("Catalog contains tracks with missing or empty audio_sha256")
    df = catalog_df.sort_values("track_id").reset_index(drop=True)
    splits_per_hash = df.groupby("audio_sha256")["split"].nunique()
    cross_split_hashes = set(splits_per_hash[splits_per_hash > 1].index.tolist())

    cross_split_mask = df["audio_sha256"].isin(cross_split_hashes)
    excluded_cross_ids = [int(t) for t in df.loc[cross_split_mask, "track_id"].tolist()]

    remaining = df.loc[~cross_split_mask].copy()
    within_dup_mask = remaining.duplicated(subset=["audio_sha256"], keep="first")
    excluded_within_ids = [int(t) for t in remaining.loc[within_dup_mask, "track_id"].tolist()]

    dedup_df = remaining.loc[~within_dup_mask].reset_index(drop=True)
    report = {
        "input_accepted_tracks": int(len(df)),
        "evaluated_unique_tracks": int(len(dedup_df)),
        "cross_split_duplicate_hashes_excluded": int(len(cross_split_hashes)),
        "cross_split_tracks_excluded_count": int(len(excluded_cross_ids)),
        "cross_split_tracks_excluded_ids": excluded_cross_ids,
        "within_split_extra_tracks_excluded_count": int(len(excluded_within_ids)),
        "within_split_extra_tracks_excluded_ids": excluded_within_ids,
        "total_excluded_duplicate_tracks": int(len(excluded_cross_ids) + len(excluded_within_ids)),
    }
    return dedup_df, report


def _genre_precision_at_k_per_query(
    index: CosineKNNIndex,
    query_ids: Sequence[int],
    query_vectors: np.ndarray,
    query_genres: Sequence[str],
    query_artists: Sequence[int],
    candidate_genre_by_id: dict[int, str],
    candidate_ids_by_artist: dict[int, list[int]],
    k: int = 10,
) -> np.ndarray:
    """Compute per-query Genre Agreement (Precision@k) excluding query and same-artist candidates."""
    scores = np.empty(len(query_ids), dtype=np.float64)
    for i, (qid, q_vec, q_genre, q_artist) in enumerate(
        zip(query_ids, query_vectors, query_genres, query_artists, strict=True)
    ):
        same_artist_ids = candidate_ids_by_artist.get(int(q_artist), ())
        neighbors = index.query_by_vector(
            query_vector=q_vec,
            k=k,
            query_track_id=int(qid),
            exclude_track_ids=same_artist_ids,
        )
        if len(neighbors) < k:
            raise RuntimeError(
                f"Query {qid} returned only {len(neighbors)}/{k} eligible candidates"
            )
        hits = sum(1 for n in neighbors if candidate_genre_by_id[n.track_id] == q_genre)
        scores[i] = hits / float(k)
    return scores


def bootstrap_mean_ci(
    values: np.ndarray,
    resamples: int = 10000,
    seed: int = 20261231,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": float(arr.mean()), "ci_low": lo, "ci_high": hi, "n": int(n)}


def artist_clustered_bootstrap_mean_ci(
    values: np.ndarray,
    artist_ids: Sequence[int],
    resamples: int = 10000,
    seed: int = 20261231,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute artist-clustered bootstrap CI resampling unique query artists with replacement."""
    arr = np.asarray(values, dtype=np.float64)
    groups: dict[int, list[float]] = {}
    for val, artist in zip(arr.tolist(), artist_ids, strict=True):
        groups.setdefault(int(artist), []).append(float(val))

    artist_keys = sorted(groups.keys())
    sums = np.array([sum(groups[a]) for a in artist_keys], dtype=np.float64)
    counts = np.array([len(groups[a]) for a in artist_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    m = len(artist_keys)
    idx = rng.integers(0, m, size=(resamples, m))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n_queries": int(len(arr)),
        "n_artists": int(m),
    }


def _evaluate_pool(
    pool_df: pd.DataFrame,
    query_df: pd.DataFrame,
    pool_audio_scaled: np.ndarray,
    query_audio_scaled: np.ndarray,
    genre_order: Sequence[str],
    fusion_weights: Sequence[float],
    k: int = 10,
) -> dict[str, np.ndarray]:
    pool_ids = [int(t) for t in pool_df["track_id"].tolist()]
    query_ids = [int(t) for t in query_df["track_id"].tolist()]
    pool_genres = [str(g) for g in pool_df["genre"].tolist()]
    query_genres = [str(g) for g in query_df["genre"].tolist()]
    query_artists = [int(a) for a in query_df["artist_id"].tolist()]

    cand_genre_by_id = dict(zip(pool_ids, pool_genres, strict=True))
    cand_ids_by_artist: dict[int, list[int]] = {}
    for tid, artist in zip(pool_ids, pool_df["artist_id"].astype(int).tolist(), strict=True):
        cand_ids_by_artist.setdefault(artist, []).append(tid)

    pool_ohe = encode_genre_onehot(pool_genres, genre_order)
    query_ohe = encode_genre_onehot(query_genres, genre_order)

    results: dict[str, np.ndarray] = {}

    audio_index = CosineKNNIndex(pool_ids, pool_audio_scaled)
    results["audio_only"] = _genre_precision_at_k_per_query(
        audio_index,
        query_ids,
        query_audio_scaled,
        query_genres,
        query_artists,
        cand_genre_by_id,
        cand_ids_by_artist,
        k=k,
    )

    genre_index = CosineKNNIndex(pool_ids, pool_ohe)
    results["genre_only"] = _genre_precision_at_k_per_query(
        genre_index,
        query_ids,
        query_ohe,
        query_genres,
        query_artists,
        cand_genre_by_id,
        cand_ids_by_artist,
        k=k,
    )

    for weight in fusion_weights:
        pool_fused = build_fused_vectors(pool_audio_scaled, pool_ohe, weight)
        query_fused = build_fused_vectors(query_audio_scaled, query_ohe, weight)
        fused_index = CosineKNNIndex(pool_ids, pool_fused)
        results[f"audio_plus_genre_w={weight:g}"] = _genre_precision_at_k_per_query(
            fused_index,
            query_ids,
            query_fused,
            query_genres,
            query_artists,
            cand_genre_by_id,
            cand_ids_by_artist,
            k=k,
        )

    return results


def _summarize_model_scores(
    scores_by_model: dict[str, np.ndarray],
    query_df: pd.DataFrame,
    fused_key: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    query_artists = query_df["artist_id"].astype(int).tolist()
    query_genres = query_df["genre"].astype(str).to_numpy()
    genre_order = sorted(set(query_genres.tolist()))

    model_summaries: dict[str, Any] = {}
    for model_name in ("audio_only", "genre_only", fused_key):
        scores = scores_by_model[model_name]
        per_genre = {
            g: {
                "mean_genre_precision_at_10": float(scores[query_genres == g].mean()),
                "n_queries": int(np.sum(query_genres == g)),
            }
            for g in genre_order
        }
        model_summaries[model_name] = {
            "metric_label": "Genre Agreement (Genre Precision@10)",
            "query_bootstrap_95ci": bootstrap_mean_ci(scores, resamples=resamples, seed=seed),
            "artist_clustered_bootstrap_95ci": artist_clustered_bootstrap_mean_ci(
                scores, query_artists, resamples=resamples, seed=seed
            ),
            "per_genre": per_genre,
        }

    paired_specs = (
        ("audio_plus_genre_minus_audio_only", fused_key, "audio_only"),
        ("audio_plus_genre_minus_genre_only", fused_key, "genre_only"),
        ("audio_only_minus_genre_only", "audio_only", "genre_only"),
    )
    paired_differences: dict[str, Any] = {}
    for label, lhs, rhs in paired_specs:
        diff = scores_by_model[lhs] - scores_by_model[rhs]
        paired_differences[label] = {
            "comparison": f"{lhs} - {rhs}",
            "metric_label": "Paired Difference in Genre Agreement (Genre Precision@10)",
            "query_bootstrap_95ci": bootstrap_mean_ci(diff, resamples=resamples, seed=seed),
            "artist_clustered_bootstrap_95ci": artist_clustered_bootstrap_mean_ci(
                diff, query_artists, resamples=resamples, seed=seed
            ),
            "queries_improved": int(np.sum(diff > 0)),
            "queries_tied": int(np.sum(diff == 0)),
            "queries_worse": int(np.sum(diff < 0)),
        }

    return {
        "models": model_summaries,
        "paired_differences": paired_differences,
    }


def run_frozen_evaluation(
    catalog_features_csv: Path,
    output_dir: Path,
    k: int = 10,
    fusion_weight_grid: Sequence[float] = DEFAULT_FUSION_WEIGHT_GRID,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261231,
) -> dict[str, Any]:
    """Execute Milestone 2 frozen fair evaluation and persist dev-fitted artifacts."""
    catalog_df = pd.read_csv(catalog_features_csv)
    expected_prefix = ["track_id", "genre", "artist_id", "split", "audio_sha256", "analyzed_duration_s"]
    if list(catalog_df.columns) != [*expected_prefix, *FEATURE_NAMES]:
        raise ValueError("catalog_features.csv columns do not match expected SongDNA v1 schema")

    artist_counts = assert_artist_disjoint_splits(catalog_df)
    dedup_df, dup_report = deduplicate_for_evaluation(catalog_df)
    genre_order = sorted(dedup_df["genre"].astype(str).unique().tolist())

    train_df = dedup_df[dedup_df["split"] == "training"].reset_index(drop=True)
    val_df = dedup_df[dedup_df["split"] == "validation"].reset_index(drop=True)
    dev_df = dedup_df[dedup_df["split"].isin(["training", "validation"])].reset_index(drop=True)
    test_df = dedup_df[dedup_df["split"] == "test"].reset_index(drop=True)

    # 1. Validation tuning: fit AudioPreprocessor strictly on training split only.
    val_scaler = AudioPreprocessor(feature_names=FEATURE_NAMES)
    val_scaler.fit(train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    dev_pool_for_val = pd.concat([train_df, val_df], ignore_index=True)
    dev_pool_scaled_val = val_scaler.transform(
        dev_pool_for_val[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    )
    val_queries_scaled = val_scaler.transform(val_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))

    val_scores = _evaluate_pool(
        pool_df=dev_pool_for_val,
        query_df=val_df,
        pool_audio_scaled=dev_pool_scaled_val,
        query_audio_scaled=val_queries_scaled,
        genre_order=genre_order,
        fusion_weights=fusion_weight_grid,
        k=k,
    )

    # Select fusion weight strictly from validation mean Genre Precision@10 (tie -> smallest w).
    val_grid_table = []
    best_w = float(fusion_weight_grid[0])
    best_val_score = -1.0
    for w in sorted(float(x) for x in fusion_weight_grid):
        key = f"audio_plus_genre_w={w:g}"
        mean_score = float(val_scores[key].mean())
        val_grid_table.append(
            {
                "fusion_weight": w,
                "validation_genre_precision_at_10": mean_score,
            }
        )
        if mean_score > best_val_score:
            best_val_score = mean_score
            best_w = w

    best_fused_key = f"audio_plus_genre_w={best_w:g}"

    # 2. Final test evaluation: fit AudioPreprocessor strictly on development (training + validation) only.
    dev_scaler = AudioPreprocessor(feature_names=FEATURE_NAMES)
    dev_scaler.fit(dev_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))

    full_eval_pool_df = pd.concat([dev_df, test_df], ignore_index=True)
    full_pool_scaled = dev_scaler.transform(
        full_eval_pool_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    )
    dev_only_scaled = dev_scaler.transform(dev_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    test_queries_scaled = dev_scaler.transform(
        test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    )

    test_scores_primary = _evaluate_pool(
        pool_df=full_eval_pool_df,
        query_df=test_df,
        pool_audio_scaled=full_pool_scaled,
        query_audio_scaled=test_queries_scaled,
        genre_order=genre_order,
        fusion_weights=(best_w,),
        k=k,
    )
    test_scores_dev_only = _evaluate_pool(
        pool_df=dev_df,
        query_df=test_df,
        pool_audio_scaled=dev_only_scaled,
        query_audio_scaled=test_queries_scaled,
        genre_order=genre_order,
        fusion_weights=(best_w,),
        k=k,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = out_dir / "eval_scaler_dev.json"
    dev_scaler.save(scaler_path)

    # Save full catalog standardized strictly with the development-fitted scaler (zero test fit).
    all_catalog_scaled = dev_scaler.transform(
        catalog_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    )
    catalog_preprocessed_df = pd.DataFrame(all_catalog_scaled, columns=list(FEATURE_NAMES))
    catalog_preprocessed_df.insert(0, "track_id", catalog_df["track_id"].to_numpy(dtype=int))
    catalog_preprocessed_path = out_dir / "catalog_preprocessed_dev.csv"
    catalog_preprocessed_df.to_csv(catalog_preprocessed_path, index=False, float_format="%.17g")

    eval_payload: dict[str, Any] = {
        "protocol_version": "eval_protocol_v1",
        "schema_version": SCHEMA_VERSION,
        "k": int(k),
        "genre_order": genre_order,
        "artist_counts_by_split": artist_counts,
        "split_counts_after_deduplication": {
            "training": int(len(train_df)),
            "validation": int(len(val_df)),
            "development_total": int(len(dev_df)),
            "test": int(len(test_df)),
            "total_evaluated_pool": int(len(full_eval_pool_df)),
        },
        "duplicate_handling": dup_report,
        "validation_tuning": {
            "scaler_fit_split": "training_only",
            "query_count": int(len(val_df)),
            "candidate_pool_size": int(len(dev_pool_for_val)),
            "audio_only_val_genre_precision_at_10": float(val_scores["audio_only"].mean()),
            "genre_only_val_genre_precision_at_10": float(val_scores["genre_only"].mean()),
            "grid_results": val_grid_table,
            "selected_fusion_weight": best_w,
            "selected_val_genre_precision_at_10": best_val_score,
        },
        "test_evaluation_primary": {
            "scaler_fit_split": "development_only (training + validation)",
            "candidate_pool": "deduplicated (training U validation U test) minus {self, same_artist}",
            "query_count": int(len(test_df)),
            "candidate_pool_size": int(len(full_eval_pool_df)),
            "selected_fusion_weight": best_w,
            "note_on_genre_agreement": (
                "Genre Precision@10 measures top-genre agreement between query and retrieved neighbors. "
                "Because genre_only and audio_plus_genre include top-genre metadata as an input feature, "
                "their scores reflect genre agreement rather than an independent acoustic-only accuracy."
            ),
            **_summarize_model_scores(
                test_scores_primary,
                test_df,
                fused_key=best_fused_key,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
        "test_evaluation_sensitivity_dev_pool_only": {
            "candidate_pool": "deduplicated (training U validation) minus {same_artist}",
            "query_count": int(len(test_df)),
            "candidate_pool_size": int(len(dev_df)),
            "selected_fusion_weight": best_w,
            **_summarize_model_scores(
                test_scores_dev_only,
                test_df,
                fused_key=best_fused_key,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
        "artifacts": {
            "eval_results_json": str(out_dir / "eval_results.json"),
            "eval_scaler_dev_json": str(scaler_path),
            "catalog_preprocessed_dev_csv": str(catalog_preprocessed_path),
        },
    }

    Path(eval_payload["artifacts"]["eval_results_json"]).write_text(
        json.dumps(eval_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return eval_payload


def _build_pool_lookups(
    pool_df: pd.DataFrame,
) -> tuple[list[int], dict[int, str], dict[int, list[int]]]:
    pool_ids = [int(t) for t in pool_df["track_id"].tolist()]
    pool_genres = [str(g) for g in pool_df["genre"].tolist()]
    cand_genre_by_id = dict(zip(pool_ids, pool_genres, strict=True))
    cand_ids_by_artist: dict[int, list[int]] = {}
    for tid, artist in zip(pool_ids, pool_df["artist_id"].astype(int).tolist(), strict=True):
        cand_ids_by_artist.setdefault(artist, []).append(tid)
    return pool_ids, cand_genre_by_id, cand_ids_by_artist


def _score_vectors_on_pool(
    pool_df: pd.DataFrame,
    query_df: pd.DataFrame,
    pool_vectors: np.ndarray,
    query_vectors: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    pool_ids, cand_genre_by_id, cand_ids_by_artist = _build_pool_lookups(pool_df)
    index = CosineKNNIndex(pool_ids, pool_vectors)
    return _genre_precision_at_k_per_query(
        index=index,
        query_ids=[int(t) for t in query_df["track_id"].tolist()],
        query_vectors=query_vectors,
        query_genres=[str(g) for g in query_df["genre"].tolist()],
        query_artists=[int(a) for a in query_df["artist_id"].tolist()],
        candidate_genre_by_id=cand_genre_by_id,
        candidate_ids_by_artist=cand_ids_by_artist,
        k=k,
    )


def _evaluate_v2_models_on_pool(
    pool_df: pd.DataFrame,
    query_df: pd.DataFrame,
    v1_scaler: AudioPreprocessor,
    retriever: EnhancedAudioRetriever,
    genre_order: Sequence[str],
    catalog_fused_weights: Sequence[float],
    k: int = 10,
) -> dict[str, np.ndarray]:
    X_pool = pool_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    X_query = query_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)

    pool_v1 = v1_scaler.transform(X_pool)
    query_v1 = v1_scaler.transform(X_query)
    pool_enh = retriever.transform_audio_only(X_pool)
    query_enh = retriever.transform_audio_only(X_query)
    pool_cs = retriever.transform_cold_start(X_pool)
    query_cs = retriever.transform_cold_start(X_query)

    scores: dict[str, np.ndarray] = {
        "raw_audio_only_v1": _score_vectors_on_pool(pool_df, query_df, pool_v1, query_v1, k=k),
        "enhanced_audio_only": _score_vectors_on_pool(pool_df, query_df, pool_enh, query_enh, k=k),
        "cold_start_audio_inferred_knn": _score_vectors_on_pool(
            pool_df, query_df, pool_cs, query_cs, k=k
        ),
    }

    pool_ohe = encode_genre_onehot(pool_df["genre"].astype(str).tolist(), genre_order)
    query_ohe = encode_genre_onehot(query_df["genre"].astype(str).tolist(), genre_order)
    for w in catalog_fused_weights:
        pool_fused = build_fused_vectors(pool_enh, pool_ohe, float(w))
        query_fused = build_fused_vectors(query_enh, query_ohe, float(w))
        scores[f"l2_catalog_fused_w={float(w):g}"] = _score_vectors_on_pool(
            pool_df, query_df, pool_fused, query_fused, k=k
        )
    return scores


def _summarize_v2_scores(
    scores_by_model: dict[str, np.ndarray],
    query_df: pd.DataFrame,
    catalog_fused_weights: Sequence[float],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    query_artists = query_df["artist_id"].astype(int).tolist()
    query_genres = query_df["genre"].astype(str).to_numpy()
    genre_order = sorted(set(query_genres.tolist()))

    cold_start_models = (
        "raw_audio_only_v1",
        "enhanced_audio_only",
        "cold_start_audio_inferred_knn",
    )
    fused_models = tuple(f"l2_catalog_fused_w={float(w):g}" for w in catalog_fused_weights)

    model_summaries: dict[str, Any] = {}
    for model_name in (*cold_start_models, *fused_models):
        scores = scores_by_model[model_name]
        is_cold_start = model_name in cold_start_models
        metric_label = (
            "Cold-Start Audio-Only Genre Agreement@10 (zero query genre metadata)"
            if is_cold_start
            else "Metadata-Assisted Genre Agreement@10 (non-cold-start catalog reference)"
        )
        per_genre = {
            g: {
                "mean_genre_agreement_at_10": float(scores[query_genres == g].mean()),
                "n_queries": int(np.sum(query_genres == g)),
            }
            for g in genre_order
        }
        model_summaries[model_name] = {
            "metric_label": metric_label,
            "cold_start_audio_only": is_cold_start,
            "query_bootstrap_95ci": bootstrap_mean_ci(scores, resamples=resamples, seed=seed),
            "artist_clustered_bootstrap_95ci": artist_clustered_bootstrap_mean_ci(
                scores, query_artists, resamples=resamples, seed=seed
            ),
            "per_genre": per_genre,
        }

    paired_specs = (
        (
            "cold_start_audio_inferred_knn_minus_raw_audio_only_v1",
            "cold_start_audio_inferred_knn",
            "raw_audio_only_v1",
        ),
        (
            "enhanced_audio_only_minus_raw_audio_only_v1",
            "enhanced_audio_only",
            "raw_audio_only_v1",
        ),
        (
            "cold_start_audio_inferred_knn_minus_enhanced_audio_only",
            "cold_start_audio_inferred_knn",
            "enhanced_audio_only",
        ),
    )
    paired_differences: dict[str, Any] = {}
    for label, lhs, rhs in paired_specs:
        diff = scores_by_model[lhs] - scores_by_model[rhs]
        paired_differences[label] = {
            "comparison": f"{lhs} - {rhs}",
            "metric_label": "Paired Difference in Cold-Start Genre Agreement@10",
            "query_bootstrap_95ci": bootstrap_mean_ci(diff, resamples=resamples, seed=seed),
            "artist_clustered_bootstrap_95ci": artist_clustered_bootstrap_mean_ci(
                diff, query_artists, resamples=resamples, seed=seed
            ),
            "queries_improved": int(np.sum(diff > 0)),
            "queries_tied": int(np.sum(diff == 0)),
            "queries_worse": int(np.sum(diff < 0)),
        }

    return {"models": model_summaries, "paired_differences": paired_differences}


def _select_seeded_test_queries(test_df: pd.DataFrame, seed: int) -> list[tuple[str, int]]:
    rng = np.random.default_rng(seed)
    selected: list[tuple[str, int]] = []
    for genre in sorted(test_df["genre"].astype(str).unique().tolist()):
        ids = sorted(int(t) for t in test_df.loc[test_df["genre"] == genre, "track_id"].tolist())
        chosen = ids[int(rng.integers(0, len(ids)))]
        selected.append((genre, chosen))
    return selected


def _write_v2_sanity_samples_md(
    out_path: Path,
    full_eval_pool_df: pd.DataFrame,
    test_df: pd.DataFrame,
    v1_scaler: AudioPreprocessor,
    retriever: EnhancedAudioRetriever,
    meta_by_id: dict[int, dict[str, Any]],
    seed: int = 20261231,
    top_k: int = 5,
) -> None:
    pool_ids, _, cand_ids_by_artist = _build_pool_lookups(full_eval_pool_df)
    X_pool = full_eval_pool_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    row_by_id = {
        int(row["track_id"]): row
        for _, row in full_eval_pool_df[
            ["track_id", "genre", "artist_id", "tempo_bpm", "rms_mean", "spectral_centroid_mean"]
        ].iterrows()
    }

    indices = {
        "raw_audio_only_v1": CosineKNNIndex(pool_ids, v1_scaler.transform(X_pool)),
        "enhanced_audio_only": CosineKNNIndex(pool_ids, retriever.transform_audio_only(X_pool)),
        "cold_start_audio_inferred_knn": CosineKNNIndex(
            pool_ids, retriever.transform_cold_start(X_pool)
        ),
    }
    mode_titles = (
        ("raw_audio_only_v1", "1. `raw_audio_only_v1` (54-D z-score SongDNA)"),
        ("enhanced_audio_only", "2. `enhanced_audio_only` (Key-Invariant Yeo-Johnson + L2)"),
        (
            "cold_start_audio_inferred_knn",
            f"3. `cold_start_audio_inferred_knn` (Audio-only RBF-SVM `C={retriever.svm_c:g}, alpha={retriever.alpha:g}`)",
        ),
    )

    seeded_queries = _select_seeded_test_queries(test_df, seed=seed)
    lines: list[str] = [
        "# TARB v2 Cold-Start Retrieval Audition Packet (`eval_protocol_v2`)",
        "",
        "## Selection Protocol & Determinism",
        f"- **Fixed seed:** `{seed}` (`numpy.random.default_rng({seed})`)",
        "- **Selection rule (identical to v1 sanity packet):** Filter deduplicated catalog to `split == 'test'`, sort genres alphabetically, sort each genre's test `track_id`s ascending, draw one query per genre via `ids[int(rng.integers(0, len(ids)))]`.",
        f"- **Selected queries:** `{seeded_queries}`",
        "- **Cold-start guarantee:** All three models receive **strictly raw 54-D SongDNA audio features** at query and indexing time (`exclude_same_artist=True`, self excluded by ID, zero test genre labels used).",
        "",
        "## Per-Query Top-5 Neighbor Comparison (8 Seeded Test Queries)",
        "",
    ]

    hits_by_mode: dict[str, list[float]] = {k: [] for k, _ in mode_titles}
    for q_idx, (q_genre, q_tid) in enumerate(seeded_queries, start=1):
        q_row = row_by_id[q_tid]
        q_meta = meta_by_id.get(q_tid, {})
        q_title = str(q_meta.get("title", f"Track {q_tid}")).replace("|", "/")
        q_artist = str(q_meta.get("artist_name", f"artist_{int(q_row['artist_id'])}")).replace("|", "/")
        q_license = str(q_meta.get("license", "N/A"))
        same_artist = cand_ids_by_artist.get(int(q_row["artist_id"]), ())

        lines.append(f"### {q_idx}. Query `{q_tid}` — {q_title} ({q_genre})")
        lines.append(f"- **Metadata:** Artist: `{q_artist}` | Genre: `{q_genre}` | License: `{q_license}`")
        lines.append(
            f"- **Measured SongDNA highlights:** `tempo_bpm = {float(q_row['tempo_bpm']):.1f} BPM`, "
            f"`rms_mean = {float(q_row['rms_mean']):.4f}`, "
            f"`spectral_centroid_mean = {float(q_row['spectral_centroid_mean']):.0f} Hz`"
        )
        lines.append("")

        for mode_key, heading in mode_titles:
            neighbors = indices[mode_key].query_by_id(
                track_id=q_tid, k=top_k, exclude_track_ids=same_artist
            )
            mode_hits = sum(1 for n in neighbors if str(row_by_id[n.track_id]["genre"]) == q_genre)
            hits_by_mode[mode_key].append(mode_hits / float(top_k))

            lines.append(f"#### {heading}")
            lines.append("")
            lines.append("| Rank | Track ID | Title | Artist | Genre | Same Genre | Cosine Dist | Tempo (BPM) | Centroid (Hz) |")
            lines.append("|---:|---:|---|---|---|:---:|---:|---:|---:|")
            for rank, nbr in enumerate(neighbors, start=1):
                n_row = row_by_id[nbr.track_id]
                n_meta = meta_by_id.get(nbr.track_id, {})
                n_title = str(n_meta.get("title", f"Track {nbr.track_id}")).replace("|", "/")
                n_artist = str(n_meta.get("artist_name", f"artist_{int(n_row['artist_id'])}")).replace("|", "/")
                n_genre = str(n_row["genre"])
                same_flag = "Yes" if n_genre == q_genre else "No"
                lines.append(
                    f"| {rank} | `{nbr.track_id}` | {n_title} | {n_artist} | {n_genre} | "
                    f"{same_flag} | {nbr.cosine_distance:.4f} | {float(n_row['tempo_bpm']):.1f} | "
                    f"{float(n_row['spectral_centroid_mean']):.0f} |"
                )
            lines.append("")

    lines.append("## 8-Query Audition Summary (Top-5 Cold-Start Genre Agreement)")
    lines.append("")
    for mode_key, _ in mode_titles:
        mean_p5 = float(np.mean(hits_by_mode[mode_key]))
        lines.append(f"- `{mode_key}`: mean Genre Agreement@{top_k} = `{mean_p5:.4f}`")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_frozen_evaluation_v2(
    catalog_features_csv: Path,
    output_dir: Path,
    catalog_manifest_json: Path | None = None,
    k: int = 10,
    svm_c_grid: Sequence[float] = DEFAULT_V2_SVM_C_GRID,
    alpha_grid: Sequence[float] = DEFAULT_V2_ALPHA_GRID,
    catalog_fused_weights: Sequence[float] = DEFAULT_V2_CATALOG_FUSED_WEIGHTS,
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261231,
) -> dict[str, Any]:
    """Execute pre-registered eval_protocol_v2 cold-start retrieval evaluation."""
    catalog_df = pd.read_csv(catalog_features_csv)
    expected_prefix = ["track_id", "genre", "artist_id", "split", "audio_sha256", "analyzed_duration_s"]
    if list(catalog_df.columns) != [*expected_prefix, *FEATURE_NAMES]:
        raise ValueError("catalog_features.csv columns do not match expected SongDNA v1 schema")

    artist_counts = assert_artist_disjoint_splits(catalog_df)
    dedup_df, dup_report = deduplicate_for_evaluation(catalog_df)
    genre_order = sorted(dedup_df["genre"].astype(str).unique().tolist())

    train_df = dedup_df[dedup_df["split"] == "training"].reset_index(drop=True)
    val_df = dedup_df[dedup_df["split"] == "validation"].reset_index(drop=True)
    dev_df = dedup_df[dedup_df["split"].isin(["training", "validation"])].reset_index(drop=True)
    test_df = dedup_df[dedup_df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_train = train_df["genre"].astype(str).tolist()
    dev_pool_for_val = pd.concat([train_df, val_df], ignore_index=True)
    X_dev_pool_val = dev_pool_for_val[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    X_val = val_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)

    # 1. Validation tuning: fit strictly on deduplicated training split only.
    val_v1_scaler = AudioPreprocessor(feature_names=FEATURE_NAMES).fit(X_train)
    val_raw_v1 = _score_vectors_on_pool(
        dev_pool_for_val,
        val_df,
        val_v1_scaler.transform(X_dev_pool_val),
        val_v1_scaler.transform(X_val),
        k=k,
    )

    sorted_cs = sorted(float(c) for c in svm_c_grid)
    sorted_alphas = sorted(float(a) for a in alpha_grid)
    sorted_fused_ws = sorted(float(w) for w in catalog_fused_weights)

    val_grid_results: list[dict[str, float]] = []
    val_enhanced_audio_mean: float | None = None
    val_l2_fused_results: list[dict[str, float]] = []
    best_c = sorted_cs[0]
    best_alpha = sorted_alphas[0]
    best_val_score = -1.0

    for svm_c in sorted_cs:
        val_retriever = EnhancedAudioRetriever(
            svm_c=svm_c,
            alpha=1.0,
            random_state=bootstrap_seed,
            feature_names=FEATURE_NAMES,
        ).fit(X_train, y_train)

        if val_enhanced_audio_mean is None:
            pool_a_tilde = val_retriever.transform_audio_only(X_dev_pool_val)
            val_a_tilde = val_retriever.transform_audio_only(X_val)
            val_enh_scores = _score_vectors_on_pool(
                dev_pool_for_val, val_df, pool_a_tilde, val_a_tilde, k=k
            )
            val_enhanced_audio_mean = float(val_enh_scores.mean())

            pool_ohe = encode_genre_onehot(dev_pool_for_val["genre"].astype(str).tolist(), genre_order)
            val_ohe = encode_genre_onehot(val_df["genre"].astype(str).tolist(), genre_order)
            for w in sorted_fused_ws:
                fused_val_scores = _score_vectors_on_pool(
                    dev_pool_for_val,
                    val_df,
                    build_fused_vectors(pool_a_tilde, pool_ohe, w),
                    build_fused_vectors(val_a_tilde, val_ohe, w),
                    k=k,
                )
                val_l2_fused_results.append(
                    {
                        "fusion_weight": w,
                        "validation_metadata_assisted_genre_agreement_at_10": float(
                            fused_val_scores.mean()
                        ),
                    }
                )

        for alpha in sorted_alphas:
            tuned_view = val_retriever.with_alpha(alpha)
            cs_scores = _score_vectors_on_pool(
                dev_pool_for_val,
                val_df,
                tuned_view.transform_cold_start(X_dev_pool_val),
                tuned_view.transform_cold_start(X_val),
                k=k,
            )
            mean_score = float(cs_scores.mean())
            val_grid_results.append(
                {
                    "svm_c": svm_c,
                    "alpha": alpha,
                    "validation_genre_agreement_at_10": mean_score,
                }
            )
            # Sorted (C ASC, alpha ASC) + strict '>' enforces smallest-C, then smallest-alpha tie-break.
            if mean_score > best_val_score:
                best_val_score = mean_score
                best_c = svm_c
                best_alpha = alpha

    # 2. Final test evaluation: fit strictly on deduplicated development (training + validation) only.
    X_dev = dev_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_dev = dev_df["genre"].astype(str).tolist()
    dev_v1_scaler = AudioPreprocessor(feature_names=FEATURE_NAMES).fit(X_dev)
    dev_retriever = EnhancedAudioRetriever(
        svm_c=best_c,
        alpha=best_alpha,
        random_state=bootstrap_seed,
        feature_names=FEATURE_NAMES,
    ).fit(X_dev, y_dev)

    full_eval_pool_df = pd.concat([dev_df, test_df], ignore_index=True)
    test_scores_primary = _evaluate_v2_models_on_pool(
        pool_df=full_eval_pool_df,
        query_df=test_df,
        v1_scaler=dev_v1_scaler,
        retriever=dev_retriever,
        genre_order=genre_order,
        catalog_fused_weights=sorted_fused_ws,
        k=k,
    )
    test_scores_dev_only = _evaluate_v2_models_on_pool(
        pool_df=dev_df,
        query_df=test_df,
        v1_scaler=dev_v1_scaler,
        retriever=dev_retriever,
        genre_order=genre_order,
        catalog_fused_weights=sorted_fused_ws,
        k=k,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_artifacts = dev_retriever.save(out_dir)

    meta_by_id: dict[int, dict[str, Any]] = {}
    manifest_candidate = catalog_manifest_json or (
        Path(catalog_features_csv).parent / "catalog_manifest.json"
    )
    if manifest_candidate.is_file():
        manifest_doc = json.loads(manifest_candidate.read_text(encoding="utf-8"))
        meta_by_id = {
            int(rec["track_id"]): rec for rec in manifest_doc.get("selected_tracks", [])
        }

    sanity_md_path = out_dir / "retrieval_sanity_samples_v2.md"
    _write_v2_sanity_samples_md(
        out_path=sanity_md_path,
        full_eval_pool_df=full_eval_pool_df,
        test_df=test_df,
        v1_scaler=dev_v1_scaler,
        retriever=dev_retriever,
        meta_by_id=meta_by_id,
        seed=bootstrap_seed,
        top_k=5,
    )

    eval_payload: dict[str, Any] = {
        "protocol_version": "eval_protocol_v2",
        "schema_version": SCHEMA_VERSION,
        "k": int(k),
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "genre_order": genre_order,
        "artist_counts_by_split": artist_counts,
        "split_counts_after_deduplication": {
            "training": int(len(train_df)),
            "validation": int(len(val_df)),
            "development_total": int(len(dev_df)),
            "test": int(len(test_df)),
            "total_evaluated_pool": int(len(full_eval_pool_df)),
        },
        "duplicate_handling": dup_report,
        "validation_tuning": {
            "fit_split": "training_only",
            "query_count": int(len(val_df)),
            "candidate_pool_size": int(len(dev_pool_for_val)),
            "raw_audio_only_v1_val_genre_agreement_at_10": float(val_raw_v1.mean()),
            "enhanced_audio_only_val_genre_agreement_at_10": float(val_enhanced_audio_mean or 0.0),
            "cold_start_grid_results": val_grid_results,
            "selected_svm_c": best_c,
            "selected_alpha": best_alpha,
            "selected_val_genre_agreement_at_10": best_val_score,
            "l2_catalog_fused_val_results": val_l2_fused_results,
        },
        "test_evaluation_primary": {
            "fit_split": "development_only (training + validation)",
            "candidate_pool": "deduplicated (training U validation U test) minus {self, same_artist}",
            "query_count": int(len(test_df)),
            "candidate_pool_size": int(len(full_eval_pool_df)),
            "selected_svm_c": best_c,
            "selected_alpha": best_alpha,
            "note_on_cold_start_vs_metadata_reference": (
                "raw_audio_only_v1, enhanced_audio_only, and cold_start_audio_inferred_knn "
                "use strictly 54 raw SongDNA audio features at query and candidate indexing time "
                "(zero query or test genre labels). l2_catalog_fused_knn is explicitly reported "
                "separately as a non-cold-start catalog metadata reference curve."
            ),
            **_summarize_v2_scores(
                test_scores_primary,
                test_df,
                catalog_fused_weights=sorted_fused_ws,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
        "test_evaluation_sensitivity_dev_pool_only": {
            "candidate_pool": "deduplicated (training U validation) minus {same_artist}",
            "query_count": int(len(test_df)),
            "candidate_pool_size": int(len(dev_df)),
            "selected_svm_c": best_c,
            "selected_alpha": best_alpha,
            **_summarize_v2_scores(
                test_scores_dev_only,
                test_df,
                catalog_fused_weights=sorted_fused_ws,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
        "artifacts": {
            "eval_results_v2_json": str(out_dir / "eval_results_v2.json"),
            "retrieval_sanity_samples_v2_md": str(sanity_md_path),
            **model_artifacts,
        },
    }

    Path(eval_payload["artifacts"]["eval_results_v2_json"]).write_text(
        json.dumps(eval_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return eval_payload
