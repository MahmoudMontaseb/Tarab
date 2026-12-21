"""Focused tests for Milestone 2 evaluation protocol and Milestone 3 acoustic analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tarb.analysis import run_acoustic_findings
from tarb.evaluation import (
    assert_artist_disjoint_splits,
    deduplicate_for_evaluation,
    run_frozen_evaluation,
)
from tarb.schema import FEATURE_NAMES


def _synthetic_catalog(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(2026)
    genres = ["Electronic", "Hip-Hop", "Rock"]
    # Electronic tightest (scale=0.1), Hip-Hop second (scale=0.3), Rock widest (scale=1.5).
    centers = {
        "Electronic": np.linspace(1.0, 2.0, 54),
        "Hip-Hop": np.linspace(-2.0, -1.0, 54),
        "Rock": np.linspace(-0.5, 0.5, 54),
    }
    scales = {"Electronic": 0.1, "Hip-Hop": 0.3, "Rock": 1.5}

    rows = []
    track_csv_lines = [
        ",set,set,track,track,track,track,track,artist,artist,album",
        ",subset,split,genre_top,title,duration,license,listens,id,name,title",
        "track_id,,,,,,,,,,",
    ]
    tid = 1
    artist_id = 100
    for split, per_genre in [("training", 12), ("validation", 6), ("test", 6)]:
        for g in genres:
            for j in range(per_genre):
                vec = centers[g] + rng.normal(0.0, scales[g], size=54)
                # Make tempo_bpm positively correlated with listens and centroid negatively correlated.
                tempo_val = 80.0 + tid * 1.5
                centroid_val = 4000.0 - tid * 20.0
                vec[FEATURE_NAMES.index("tempo_bpm")] = tempo_val
                vec[FEATURE_NAMES.index("spectral_centroid_mean")] = centroid_val
                listens_val = int(100 + tid * 50)
                sha = f"hash_{tid:04d}"
                # Group 2 tracks per artist within the SAME split to test same-artist exclusion.
                if j % 2 == 0:
                    artist_id += 1
                row = {
                    "track_id": tid,
                    "genre": g,
                    "artist_id": artist_id,
                    "split": split,
                    "audio_sha256": sha,
                    "analyzed_duration_s": 30.0,
                }
                for name, val in zip(FEATURE_NAMES, vec, strict=True):
                    row[name] = float(val)
                rows.append(row)
                track_csv_lines.append(
                    f"{tid},small,{split},{g},Song {tid},30,CC BY 4.0,{listens_val},{artist_id},Artist {artist_id},Alb"
                )
                tid += 1

    # Inject one cross-split duplicate (same hash in training and test) and one within-split duplicate.
    rows[0]["audio_sha256"] = "cross_split_dup"
    rows[-1]["audio_sha256"] = "cross_split_dup"
    rows[2]["audio_sha256"] = "within_train_dup"
    rows[3]["audio_sha256"] = "within_train_dup"

    catalog_csv = tmp_path / "catalog_features.csv"
    pd.DataFrame(rows).to_csv(catalog_csv, index=False)
    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text("\n".join(track_csv_lines) + "\n", encoding="utf-8")
    return catalog_csv, tracks_csv


def test_artist_overlap_raises_and_duplicate_filter_excludes_cross_and_within_split_dups(
    tmp_path: Path,
) -> None:
    catalog_csv, _ = _synthetic_catalog(tmp_path)
    df = pd.read_csv(catalog_csv)

    counts = assert_artist_disjoint_splits(df)
    assert all(c > 0 for c in counts.values())

    dedup_df, report = deduplicate_for_evaluation(df)
    assert report["cross_split_duplicate_hashes_excluded"] == 1
    assert report["cross_split_tracks_excluded_count"] == 2
    assert report["within_split_extra_tracks_excluded_count"] == 1
    assert len(dedup_df) == len(df) - 3
    assert "cross_split_dup" not in set(dedup_df["audio_sha256"])

    # Introduce artist leakage across training and test -> must raise ValueError.
    leaked = df.copy()
    test_idx = leaked.index[leaked["split"] == "test"][0]
    train_artist = leaked.loc[leaked["split"] == "training", "artist_id"].iloc[0]
    leaked.loc[test_idx, "artist_id"] = train_artist
    with pytest.raises(ValueError, match="Artist leakage"):
        assert_artist_disjoint_splits(leaked)


def test_frozen_evaluation_and_acoustic_findings_end_to_end(tmp_path: Path) -> None:
    catalog_csv, tracks_csv = _synthetic_catalog(tmp_path)
    eval_dir = tmp_path / "eval"
    analysis_dir = tmp_path / "analysis"

    eval_out = run_frozen_evaluation(
        catalog_features_csv=catalog_csv,
        output_dir=eval_dir,
        k=5,
        fusion_weight_grid=(0.5, 2.0, 4.0),
        bootstrap_resamples=200,
        bootstrap_seed=42,
    )
    assert eval_out["duplicate_handling"]["cross_split_tracks_excluded_count"] == 2
    assert eval_out["validation_tuning"]["selected_fusion_weight"] in (0.5, 2.0, 4.0)
    primary = eval_out["test_evaluation_primary"]
    assert set(primary["paired_differences"].keys()) == {
        "audio_plus_genre_minus_audio_only",
        "audio_plus_genre_minus_genre_only",
        "audio_only_minus_genre_only",
    }

    findings = run_acoustic_findings(
        catalog_features_csv=catalog_csv,
        dev_scaler_json=eval_dir / "eval_scaler_dev.json",
        tracks_csv=tracks_csv,
        output_dir=analysis_dir,
        compactness_resamples=200,
        spearman_resamples=200,
        seed=42,
    )
    ranked_genres = [r["genre"] for r in findings["compactness"]["ranking_all_dedup"]]
    assert ranked_genres[0] == "Electronic"
    assert ranked_genres[1] == "Hip-Hop"
    assert findings["compactness"]["electronic_hiphop_test"]["verdict"] == "supported"
    assert findings["popularity_correlations"]["tempo_bpm_vs_listens"]["spearman_rho"] > 0.9
    assert (
        findings["popularity_correlations"]["spectral_centroid_mean_vs_listens"]["spearman_rho"]
        < -0.9
    )


def test_dev_scaler_is_invariant_to_test_split_perturbation(tmp_path: Path) -> None:
    catalog_csv, _ = _synthetic_catalog(tmp_path)
    out_a = tmp_path / "eval_a"
    out_b = tmp_path / "eval_b"

    run_frozen_evaluation(
        catalog_features_csv=catalog_csv,
        output_dir=out_a,
        k=5,
        fusion_weight_grid=(1.0,),
        bootstrap_resamples=100,
    )

    perturbed_df = pd.read_csv(catalog_csv)
    perturbed_df.loc[perturbed_df["split"] == "test", list(FEATURE_NAMES)] += 9999.0
    perturbed_csv = tmp_path / "catalog_perturbed.csv"
    perturbed_df.to_csv(perturbed_csv, index=False)

    run_frozen_evaluation(
        catalog_features_csv=perturbed_csv,
        output_dir=out_b,
        k=5,
        fusion_weight_grid=(1.0,),
        bootstrap_resamples=100,
    )

    scaler_a = pd.read_json(out_a / "eval_scaler_dev.json")
    scaler_b = pd.read_json(out_b / "eval_scaler_dev.json")
    assert np.allclose(scaler_a["mean"], scaler_b["mean"], rtol=0.0, atol=1e-12)
    assert np.allclose(scaler_a["scale"], scaler_b["scale"], rtol=0.0, atol=1e-12)
