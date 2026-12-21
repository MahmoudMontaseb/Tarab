"""Milestone 3 acoustic findings: genre compactness and popularity correlations.

All compactness metrics are defined prior to inspection and computed strictly in
the standardized 54-D audio-only feature space (transformed by the development-
fitted AudioPreprocessor). FMA listen counts are loaded exclusively here and
never enter the retrieval path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from tarb.evaluation import (
    artist_clustered_bootstrap_mean_ci,
    bootstrap_mean_ci,
    deduplicate_for_evaluation,
)
from tarb.retrieval import AudioPreprocessor
from tarb.schema import FEATURE_NAMES, SCHEMA_VERSION


def _load_fma_small_listens(tracks_csv: Path) -> pd.Series:
    """Load FMA ('track', 'listens') strictly for offline statistical analysis."""
    raw = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    subset_col = ("set", "subset")
    listens_col = ("track", "listens")
    if subset_col not in raw.columns or listens_col not in raw.columns:
        raise ValueError("tracks.csv does not contain expected FMA listens column")
    small = raw[raw[subset_col] == "small"]
    series = pd.to_numeric(small[listens_col], errors="coerce")
    series.index = small.index.astype(int)
    series.name = "listens"
    return series


def _genre_compactness_table(
    audio_scaled: np.ndarray,
    genres: np.ndarray,
    resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compute pre-specified compactness metrics for all genres in standardized audio space."""
    norms = np.linalg.norm(audio_scaled, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    unit_vecs = audio_scaled / safe_norms

    rows: list[dict[str, Any]] = []
    for genre in sorted(set(genres.tolist())):
        mask = genres == genre
        X_g = audio_scaled[mask]
        U_g = unit_vecs[mask]
        n_g = int(X_g.shape[0])
        if n_g < 2:
            raise ValueError(f"Genre {genre!r} has fewer than 2 tracks ({n_g})")

        # Primary metric: mean cosine distance to L2-normalized genre centroid.
        sum_u = U_g.sum(axis=0)
        sum_u_norm = float(np.linalg.norm(sum_u))
        centroid_u = sum_u / sum_u_norm if sum_u_norm > 0.0 else np.zeros_like(sum_u)
        cos_dists_to_centroid = np.clip(1.0 - (U_g @ centroid_u), 0.0, 2.0)

        # Exact mean pairwise intra-genre cosine distance: 1 - (||sum(u)||^2 - sum(||u||^2)) / (n*(n-1)).
        sum_sq_norms = float(np.sum(U_g * U_g))
        mean_pairwise_cos_dist = float(
            1.0 - ((sum_u_norm**2 - sum_sq_norms) / float(n_g * (n_g - 1)))
        )

        # Secondary Euclidean metric: mean Euclidean distance to standardized genre mean vector.
        mean_vec = X_g.mean(axis=0)
        euclid_dists = np.linalg.norm(X_g - mean_vec, axis=1)

        cos_ci = bootstrap_mean_ci(cos_dists_to_centroid, resamples=resamples, seed=seed)
        euc_ci = bootstrap_mean_ci(euclid_dists, resamples=resamples, seed=seed)

        rows.append(
            {
                "genre": str(genre),
                "n_tracks": n_g,
                "mean_cosine_dist_to_centroid": cos_ci["mean"],
                "mean_cosine_dist_ci_low": cos_ci["ci_low"],
                "mean_cosine_dist_ci_high": cos_ci["ci_high"],
                "median_cosine_dist_to_centroid": float(np.median(cos_dists_to_centroid)),
                "mean_pairwise_cosine_dist": mean_pairwise_cos_dist,
                "mean_euclidean_dist_to_centroid": euc_ci["mean"],
                "mean_euclidean_dist_ci_low": euc_ci["ci_low"],
                "mean_euclidean_dist_ci_high": euc_ci["ci_high"],
            }
        )

    rows.sort(key=lambda r: (r["mean_cosine_dist_to_centroid"], r["genre"]))
    for rank, row in enumerate(rows, start=1):
        row["compactness_rank_cosine"] = rank

    euc_sorted = sorted(rows, key=lambda r: (r["mean_euclidean_dist_to_centroid"], r["genre"]))
    euc_rank_by_genre = {r["genre"]: idx for idx, r in enumerate(euc_sorted, start=1)}
    for row in rows:
        row["compactness_rank_euclidean"] = euc_rank_by_genre[row["genre"]]

    return rows


def _bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    resamples: int,
    seed: int,
    alpha: float = 0.05,
    chunk_size: int = 200,
) -> dict[str, Any]:
    """Compute exact Spearman rank correlation with chunked 2-D rankdata bootstrap CI."""
    res = spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)

    rng = np.random.default_rng(seed)
    n = len(x)
    boot_rhos = np.empty(resamples, dtype=np.float64)

    offset = 0
    while offset < resamples:
        batch = min(chunk_size, resamples - offset)
        idx = rng.integers(0, n, size=(batch, n))
        rx = rankdata(x[idx], axis=1)
        ry = rankdata(y[idx], axis=1)
        rx_c = rx - rx.mean(axis=1, keepdims=True)
        ry_c = ry - ry.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(rx_c, axis=1) * np.linalg.norm(ry_c, axis=1)
        num = np.sum(rx_c * ry_c, axis=1)
        boot_rhos[offset : offset + batch] = np.where(denom > 0.0, num / denom, np.nan)
        offset += batch

    finite_rhos = boot_rhos[np.isfinite(boot_rhos)]
    if finite_rhos.size == 0:
        lo, hi = float("nan"), float("nan")
    else:
        lo = float(np.quantile(finite_rhos, alpha / 2.0))
        hi = float(np.quantile(finite_rhos, 1.0 - alpha / 2.0))
    direction = "positive" if rho > 0 else ("negative" if rho < 0 else "zero")
    return {
        "n": int(n),
        "spearman_rho": rho,
        "p_value": pval,
        "direction": direction,
        "ci_95_low": lo,
        "ci_95_high": hi,
        "ci_excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and ((lo > 0.0) or (hi < 0.0))),
    }


def run_acoustic_findings(
    catalog_features_csv: Path,
    dev_scaler_json: Path,
    tracks_csv: Path,
    output_dir: Path,
    compactness_resamples: int = 10000,
    spearman_resamples: int = 10000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compute Milestone 3 genre compactness rankings and popularity correlations."""
    catalog_df = pd.read_csv(catalog_features_csv)
    dedup_df, dup_report = deduplicate_for_evaluation(catalog_df)

    scaler = AudioPreprocessor.load(dev_scaler_json, expected_feature_names=FEATURE_NAMES)
    audio_scaled_all = scaler.transform(dedup_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    genres_all = dedup_df["genre"].astype(str).to_numpy()

    compactness_all = _genre_compactness_table(
        audio_scaled_all, genres_all, resamples=compactness_resamples, seed=seed
    )
    if len(compactness_all) < 2:
        raise ValueError("Acoustic compactness comparison requires at least 2 genres")

    dev_mask = dedup_df["split"].isin(["training", "validation"]).to_numpy()
    compactness_dev = _genre_compactness_table(
        audio_scaled_all[dev_mask],
        genres_all[dev_mask],
        resamples=compactness_resamples,
        seed=seed,
    )

    top2_genres_cos = [compactness_all[0]["genre"], compactness_all[1]["genre"]]
    rank_map_cos = {r["genre"]: r["compactness_rank_cosine"] for r in compactness_all}
    rank_map_euc = {r["genre"]: r["compactness_rank_euclidean"] for r in compactness_all}
    elec_rank = rank_map_cos.get("Electronic")
    hiphop_rank = rank_map_cos.get("Hip-Hop")
    if set(top2_genres_cos) == {"Electronic", "Hip-Hop"}:
        hypothesis_status = "supported"
    elif (elec_rank is not None and elec_rank <= 2) or (hiphop_rank is not None and hiphop_rank <= 2):
        hypothesis_status = "partially_supported"
    else:
        hypothesis_status = "not_supported"

    listens_series = _load_fma_small_listens(tracks_csv)
    merged = dedup_df[["track_id", "genre", "tempo_bpm", "spectral_centroid_mean"]].copy()
    merged["listens"] = merged["track_id"].map(listens_series)
    valid_pop = merged.dropna(subset=["listens", "tempo_bpm", "spectral_centroid_mean"]).copy()

    listens_vals = valid_pop["listens"].to_numpy(dtype=np.float64)
    tempo_vals = valid_pop["tempo_bpm"].to_numpy(dtype=np.float64)
    centroid_vals = valid_pop["spectral_centroid_mean"].to_numpy(dtype=np.float64)

    tempo_corr = _bootstrap_spearman_ci(
        tempo_vals, listens_vals, resamples=spearman_resamples, seed=seed
    )
    centroid_corr = _bootstrap_spearman_ci(
        centroid_vals, listens_vals, resamples=spearman_resamples, seed=seed + 1
    )

    per_genre_pop: dict[str, Any] = {}
    for genre in sorted(valid_pop["genre"].unique().tolist()):
        sub = valid_pop[valid_pop["genre"] == genre]
        l_g = sub["listens"].to_numpy(dtype=np.float64)
        t_res = spearmanr(sub["tempo_bpm"].to_numpy(dtype=np.float64), l_g)
        c_res = spearmanr(sub["spectral_centroid_mean"].to_numpy(dtype=np.float64), l_g)
        per_genre_pop[str(genre)] = {
            "n": int(len(sub)),
            "tempo_bpm_vs_listens": {
                "spearman_rho": float(t_res.statistic),
                "p_value": float(t_res.pvalue),
            },
            "spectral_centroid_mean_vs_listens": {
                "spearman_rho": float(c_res.statistic),
                "p_value": float(c_res.pvalue),
            },
        }

    payload = {
        "protocol_version": "eval_protocol_v1",
        "schema_version": SCHEMA_VERSION,
        "duplicate_handling": dup_report,
        "compactness": {
            "feature_space": "54-D standardized audio-only space (development-fitted AudioPreprocessor)",
            "primary_metric": "mean_cosine_dist_to_centroid (lower = more compact)",
            "all_dedup_tracks_n": int(len(dedup_df)),
            "ranking_all_dedup": compactness_all,
            "ranking_development_only_sensitivity": compactness_dev,
            "electronic_hiphop_test": {
                "top_2_observed_cosine": top2_genres_cos,
                "electronic_rank_cosine": elec_rank,
                "hiphop_rank_cosine": hiphop_rank,
                "electronic_rank_euclidean": rank_map_euc.get("Electronic"),
                "hiphop_rank_euclidean": rank_map_euc.get("Hip-Hop"),
                "verdict": hypothesis_status,
            },
        },
        "popularity_correlations": {
            "target": "FMA ('track', 'listens')",
            "n_tracks": int(len(valid_pop)),
            "bootstrap_resamples": int(spearman_resamples),
            "tempo_bpm_vs_listens": tempo_corr,
            "spectral_centroid_mean_vs_listens": centroid_corr,
            "per_genre_spearman": per_genre_pop,
        },
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "acoustic_findings.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["output_json"] = str(out_path)
    return payload


def _local_knn_compactness_table(
    audio_scaled: np.ndarray,
    genres: np.ndarray,
    artist_ids: np.ndarray,
    k: int,
    resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compute Global Single-Centroid and Local k-NN Intra-Genre Compactness side by side."""
    base_rows = _genre_compactness_table(audio_scaled, genres, resamples=resamples, seed=seed)
    by_genre = {row["genre"]: dict(row) for row in base_rows}

    norms = np.linalg.norm(audio_scaled, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    unit_vecs = audio_scaled / safe_norms

    for genre in sorted(by_genre.keys()):
        mask = genres == genre
        U_g = unit_vecs[mask]
        artists_g = artist_ids[mask]
        same_artist = artists_g[:, None] == artists_g[None, :]
        eligible_counts = np.sum(~same_artist, axis=1)
        if int(eligible_counts.min()) < k:
            raise ValueError(
                f"Genre {genre!r} has a track with only {int(eligible_counts.min())}/{k} "
                "different-artist same-genre neighbors"
            )

        cos_dists = np.clip(1.0 - (U_g @ U_g.T), 0.0, 2.0)
        cos_dists[same_artist] = np.inf
        # Index k - 1 partitions the exact k smallest different-artist distances into [:, :k].
        track_local_means = np.partition(cos_dists, k - 1, axis=1)[:, :k].mean(axis=1)

        local_ci = bootstrap_mean_ci(track_local_means, resamples=resamples, seed=seed)
        local_artist_ci = artist_clustered_bootstrap_mean_ci(
            track_local_means, artists_g.tolist(), resamples=resamples, seed=seed
        )

        row = by_genre[genre]
        row["local_knn_k"] = int(k)
        row["mean_local_10nn_cosine_dist"] = local_ci["mean"]
        row["mean_local_10nn_ci_low"] = local_ci["ci_low"]
        row["mean_local_10nn_ci_high"] = local_ci["ci_high"]
        row["mean_local_10nn_artist_ci_low"] = local_artist_ci["ci_low"]
        row["mean_local_10nn_artist_ci_high"] = local_artist_ci["ci_high"]
        row["median_local_10nn_cosine_dist"] = float(np.median(track_local_means))

    rows = list(by_genre.values())
    rows.sort(key=lambda r: (r["mean_local_10nn_cosine_dist"], r["genre"]))
    for rank, row in enumerate(rows, start=1):
        row["compactness_rank_local_10nn"] = rank
        row["rank_shift_centroid_minus_local"] = int(row["compactness_rank_cosine"] - rank)

    return rows


def _fit_ridge_log1p_listens(
    dedup_df: pd.DataFrame,
    audio_scaled_all: np.ndarray,
    listens_series: pd.Series,
    ridge_alpha: float = 10.0,
) -> dict[str, Any]:
    """Fit Ridge(alpha=10.0) on dev-standardized 54-D audio predicting log1p(listens)."""
    listens_col = dedup_df["track_id"].map(listens_series)
    valid_mask = listens_col.notna().to_numpy()
    splits = dedup_df["split"].astype(str).to_numpy()

    dev_mask = valid_mask & np.isin(splits, ["training", "validation"])
    test_mask = valid_mask & (splits == "test")

    X_dev = audio_scaled_all[dev_mask]
    y_dev = np.log1p(listens_col.to_numpy(dtype=np.float64)[dev_mask])
    X_test = audio_scaled_all[test_mask]
    y_test = np.log1p(listens_col.to_numpy(dtype=np.float64)[test_mask])

    model = Ridge(alpha=float(ridge_alpha))
    model.fit(X_dev, y_dev)

    dev_pred = model.predict(X_dev)
    test_pred = model.predict(X_test)
    dev_r2 = float(r2_score(y_dev, dev_pred))
    test_r2 = float(r2_score(y_test, test_pred))
    test_rmse = float(np.sqrt(np.mean((y_test - test_pred) ** 2)))

    coef_rows = [
        {
            "feature": name,
            "standardized_coef": float(coef),
            "abs_coef": float(abs(coef)),
        }
        for name, coef in zip(FEATURE_NAMES, model.coef_, strict=True)
    ]
    coef_rows.sort(key=lambda r: (-r["abs_coef"], r["feature"]))

    return {
        "model": f"Ridge(alpha={float(ridge_alpha):g})",
        "target": "log1p(FMA listens)",
        "fit_split": "development (training + validation)",
        "eval_split": "test",
        "n_dev": int(X_dev.shape[0]),
        "n_test": int(X_test.shape[0]),
        "intercept": float(model.intercept_),
        "dev_r2": dev_r2,
        "test_r2": test_r2,
        "test_rmse_log1p": test_rmse,
        "top_10_by_abs_coef": coef_rows[:10],
        "all_54_standardized_coefficients": coef_rows,
    }


def run_acoustic_findings_v2(
    catalog_features_csv: Path,
    dev_scaler_json: Path,
    tracks_csv: Path,
    output_dir: Path,
    local_k: int = 10,
    ridge_alpha: float = 10.0,
    compactness_resamples: int = 10000,
    spearman_resamples: int = 10000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compute v2 Global vs Local 10-NN compactness and multivariate log1p(listens) analysis."""
    catalog_df = pd.read_csv(catalog_features_csv)
    dedup_df, dup_report = deduplicate_for_evaluation(catalog_df)

    scaler = AudioPreprocessor.load(dev_scaler_json, expected_feature_names=FEATURE_NAMES)
    audio_scaled_all = scaler.transform(dedup_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    genres_all = dedup_df["genre"].astype(str).to_numpy()
    artists_all = dedup_df["artist_id"].astype(int).to_numpy()

    compactness_all = _local_knn_compactness_table(
        audio_scaled_all,
        genres_all,
        artists_all,
        k=local_k,
        resamples=compactness_resamples,
        seed=seed,
    )
    dev_mask = dedup_df["split"].isin(["training", "validation"]).to_numpy()
    compactness_dev = _local_knn_compactness_table(
        audio_scaled_all[dev_mask],
        genres_all[dev_mask],
        artists_all[dev_mask],
        k=local_k,
        resamples=compactness_resamples,
        seed=seed,
    )

    listens_series = _load_fma_small_listens(tracks_csv)
    pop_cols = ["track_id", "genre", "tempo_bpm", "spectral_centroid_mean", "spectral_rolloff_mean"]
    merged = dedup_df[pop_cols].copy()
    merged["listens"] = merged["track_id"].map(listens_series)
    valid_pop = merged.dropna(
        subset=["listens", "tempo_bpm", "spectral_centroid_mean", "spectral_rolloff_mean"]
    ).copy()

    listens_vals = valid_pop["listens"].to_numpy(dtype=np.float64)
    univariate_spearman = {
        "tempo_bpm_vs_listens": _bootstrap_spearman_ci(
            valid_pop["tempo_bpm"].to_numpy(dtype=np.float64),
            listens_vals,
            resamples=spearman_resamples,
            seed=seed,
        ),
        "spectral_centroid_mean_vs_listens": _bootstrap_spearman_ci(
            valid_pop["spectral_centroid_mean"].to_numpy(dtype=np.float64),
            listens_vals,
            resamples=spearman_resamples,
            seed=seed + 1,
        ),
        "spectral_rolloff_mean_vs_listens": _bootstrap_spearman_ci(
            valid_pop["spectral_rolloff_mean"].to_numpy(dtype=np.float64),
            listens_vals,
            resamples=spearman_resamples,
            seed=seed + 2,
        ),
    }

    ridge_summary = _fit_ridge_log1p_listens(
        dedup_df=dedup_df,
        audio_scaled_all=audio_scaled_all,
        listens_series=listens_series,
        ridge_alpha=ridge_alpha,
    )

    payload: dict[str, Any] = {
        "protocol_version": "eval_protocol_v2",
        "schema_version": SCHEMA_VERSION,
        "duplicate_handling": dup_report,
        "compactness": {
            "feature_space": "54-D standardized audio-only space (development-fitted AudioPreprocessor)",
            "global_metric": "mean_cosine_dist_to_centroid (lower = more globally compact)",
            "local_metric": (
                f"mean_local_{local_k}nn_cosine_dist: mean cosine distance to each track's "
                f"k={local_k} nearest same-genre, different-artist neighbors (lower = tighter local clusters)"
            ),
            "all_dedup_tracks_n": int(len(dedup_df)),
            "development_only_tracks_n": int(np.sum(dev_mask)),
            "ranking_all_dedup": compactness_all,
            "ranking_development_only_sensitivity": compactness_dev,
        },
        "popularity_analysis": {
            "target": "FMA ('track', 'listens') loaded strictly outside retrieval path",
            "n_tracks": int(len(valid_pop)),
            "bootstrap_resamples": int(spearman_resamples),
            "univariate_spearman": univariate_spearman,
            "multivariate_ridge_log1p_listens": ridge_summary,
        },
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "acoustic_findings_v2.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["output_json"] = str(out_path)
    return payload
