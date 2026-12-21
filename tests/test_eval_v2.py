"""Focused tests for eval_protocol_v2 cold-start retrieval, integrity, and local compactness."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from tarb.analysis import _local_knn_compactness_table
from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.evaluation import run_frozen_evaluation_v2
from tarb.retrieval import (
    AudioPreprocessor,
    ENHANCED_META_FILENAME,
    ENHANCED_MODEL_FILENAME,
    ENHANCED_SHA256_FILENAME,
    EnhancedAudioRetriever,
    chroma_feature_indices,
    sort_chroma_descending,
)
from tarb.schema import FEATURE_NAMES


def _build_synthetic_catalog(seed: int = 42) -> pd.DataFrame:
    """Create a small artist-disjoint catalog across 3 genres and 3 splits."""
    rng = np.random.default_rng(seed)
    genres = ("Electronic", "Folk", "Hip-Hop")
    centers = {
        "Electronic": rng.normal(loc=1.5, scale=0.4, size=54),
        "Folk": rng.normal(loc=-1.2, scale=0.4, size=54),
        "Hip-Hop": rng.normal(loc=0.2, scale=0.8, size=54),
    }

    rows: list[dict[str, object]] = []
    track_id = 100
    artist_id = 1
    split_artist_counts = (("training", 14), ("validation", 6), ("test", 6))
    for split_name, artists_per_genre in split_artist_counts:
        for genre in genres:
            for _ in range(artists_per_genre):
                for _ in range(2):
                    vec = centers[genre] + rng.normal(scale=0.35, size=54)
                    # Keep chroma energies positive like real STFT chroma.
                    for idx in chroma_feature_indices(FEATURE_NAMES):
                        vec[idx] = abs(vec[idx]) + 0.05
                    row: dict[str, object] = {
                        "track_id": track_id,
                        "genre": genre,
                        "artist_id": artist_id,
                        "split": split_name,
                        "audio_sha256": f"sha_{track_id:06d}",
                        "analyzed_duration_s": 30.0,
                    }
                    for name, val in zip(FEATURE_NAMES, vec, strict=True):
                        row[name] = float(val)
                    rows.append(row)
                    track_id += 1
                artist_id += 1
    return pd.DataFrame(rows)


def test_chroma_descending_sort_preserves_shape_and_is_invariant_to_cyclic_pitch_shifts() -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(16, 54))
    chroma_idx = list(chroma_feature_indices(FEATURE_NAMES))
    non_chroma_idx = [i for i in range(54) if i not in set(chroma_idx)]
    raw[:, chroma_idx] = rng.uniform(0.0, 1.0, size=(16, 12))

    baseline = sort_chroma_descending(raw)
    assert baseline.shape == (16, 54)
    np.testing.assert_array_equal(baseline[:, non_chroma_idx], raw[:, non_chroma_idx])
    assert bool(np.all(np.diff(baseline[:, chroma_idx], axis=1) <= 0.0))

    for shift in range(1, 12):
        transposed = raw.copy()
        transposed[:, chroma_idx] = np.roll(raw[:, chroma_idx], shift=shift, axis=1)
        shifted_sorted = sort_chroma_descending(transposed)
        np.testing.assert_array_equal(shifted_sorted, baseline)


def test_development_fitting_is_bit_identical_when_test_features_and_labels_are_perturbed(
    tmp_path: Path,
) -> None:
    catalog_a = _build_synthetic_catalog(seed=101)
    catalog_b = catalog_a.copy(deep=True)

    # Radically perturb BOTH features and genre labels of all test-split rows.
    test_mask = catalog_b["split"] == "test"
    for col in FEATURE_NAMES:
        catalog_b.loc[test_mask, col] = catalog_b.loc[test_mask, col] * -50.0 + 999.0
    rotated_labels = {"Electronic": "Folk", "Folk": "Hip-Hop", "Hip-Hop": "Electronic"}
    catalog_b.loc[test_mask, "genre"] = catalog_b.loc[test_mask, "genre"].map(rotated_labels)

    csv_a = tmp_path / "catalog_a.csv"
    csv_b = tmp_path / "catalog_b.csv"
    catalog_a.to_csv(csv_a, index=False)
    catalog_b.to_csv(csv_b, index=False)

    dir_a = tmp_path / "eval_a"
    dir_b = tmp_path / "eval_b"
    run_frozen_evaluation_v2(
        catalog_features_csv=csv_a,
        output_dir=dir_a,
        k=3,
        svm_c_grid=(1.0,),
        alpha_grid=(0.5, 1.0),
        catalog_fused_weights=(1.0,),
        bootstrap_resamples=100,
        bootstrap_seed=20261231,
    )
    run_frozen_evaluation_v2(
        catalog_features_csv=csv_b,
        output_dir=dir_b,
        k=3,
        svm_c_grid=(1.0,),
        alpha_grid=(0.5, 1.0),
        catalog_fused_weights=(1.0,),
        bootstrap_resamples=100,
        bootstrap_seed=20261231,
    )

    ret_a = EnhancedAudioRetriever.load(dir_a)
    ret_b = EnhancedAudioRetriever.load(dir_b)
    assert ret_a.svm_c == ret_b.svm_c
    assert ret_a.alpha == ret_b.alpha
    assert ret_a.genre_order_ == ret_b.genre_order_

    unperturbed_queries = catalog_a.loc[catalog_a["split"] == "test", list(FEATURE_NAMES)].to_numpy(
        dtype=np.float64
    )
    np.testing.assert_array_equal(
        ret_a.transform_audio_only(unperturbed_queries),
        ret_b.transform_audio_only(unperturbed_queries),
    )
    np.testing.assert_array_equal(
        ret_a.transform_cold_start(unperturbed_queries),
        ret_b.transform_cold_start(unperturbed_queries),
    )


def test_cold_start_transforms_accept_no_genre_and_dashboard_serves_v2_without_touching_lyrics_cache(
    tmp_path: Path,
) -> None:
    for method in (
        EnhancedAudioRetriever.transform_audio_only,
        EnhancedAudioRetriever.predict_genre_proba,
        EnhancedAudioRetriever.transform_cold_start,
    ):
        params = list(inspect.signature(method).parameters.keys())
        assert params == ["self", "X_audio"]

    catalog_df = _build_synthetic_catalog(seed=77)
    X_dev = catalog_df.loc[
        catalog_df["split"].isin(["training", "validation"]), list(FEATURE_NAMES)
    ].to_numpy(dtype=np.float64)
    y_dev = catalog_df.loc[
        catalog_df["split"].isin(["training", "validation"]), "genre"
    ].astype(str).tolist()

    retriever = EnhancedAudioRetriever(svm_c=1.0, alpha=1.0, random_state=20261231).fit(X_dev, y_dev)
    with pytest.raises(TypeError):
        retriever.transform_cold_start(X_dev[:2], y_genre=y_dev[:2])  # type: ignore[call-arg]

    v2_dir = tmp_path / "eval_v2"
    retriever.save(v2_dir)

    lyrics_cache_dir = tmp_path / "lyrics_cache"
    lyrics_cache_dir.mkdir()
    sentinel = lyrics_cache_dir / "sentinel.json"
    sentinel.write_text('{"unchanged": true}', encoding="utf-8")

    # Build minimal manifest and scaler for dashboard cold_start endpoint check.
    manifest_tracks = [
        {
            "track_id": int(row["track_id"]),
            "genre": str(row["genre"]),
            "title": f"Track {int(row['track_id'])}",
            "artist_id": int(row["artist_id"]),
            "artist_name": f"Artist {int(row['artist_id'])}",
            "album_title": "Album",
            "license": "CC BY 4.0",
            "split": str(row["split"]),
            "audio_relpath": f"{int(row['track_id']):06d}.mp3",
            "audio_sha256": str(row["audio_sha256"]),
            "analyzed_duration_s": 30.0,
        }
        for _, row in catalog_df.iterrows()
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"selected_tracks": manifest_tracks}), encoding="utf-8")
    features_csv = tmp_path / "features.csv"
    catalog_df.to_csv(features_csv, index=False)
    scaler_json = tmp_path / "scaler.json"
    AudioPreprocessor(feature_names=FEATURE_NAMES).fit(X_dev).save(scaler_json)

    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=tmp_path / "audio",
        fusion_weight=1.0,
        v2_model_dir=v2_dir,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/catalog") as resp:
            cat = json.loads(resp.read().decode("utf-8"))
            assert cat["v2_model_ready"] is True
            assert cat["available_modes"] == ["audio", "cold_start", "fused"]

        query_tid = int(catalog_df["track_id"].iloc[0])
        for mode in ("audio", "cold_start", "fused"):
            with urllib.request.urlopen(
                f"{base}/api/query?track_id={query_tid}&mode={mode}&k=3&exclude_same_artist=1"
            ) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                assert payload["mode"] == mode
                assert len(payload["neighbors"]) == 3
                assert query_tid not in [n["track_id"] for n in payload["neighbors"]]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert sorted(p.name for p in lyrics_cache_dir.iterdir()) == ["sentinel.json"]
    assert sentinel.read_text(encoding="utf-8") == '{"unchanged": true}'


def test_sha256_integrity_verification_rejects_tampered_v2_model_artifacts(tmp_path: Path) -> None:
    catalog_df = _build_synthetic_catalog(seed=55)
    X_dev = catalog_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_dev = catalog_df["genre"].astype(str).tolist()
    retriever = EnhancedAudioRetriever(svm_c=1.0, alpha=0.5, random_state=20261231).fit(X_dev, y_dev)

    model_dir = tmp_path / "model_v2"
    retriever.save(model_dir)

    loaded = EnhancedAudioRetriever.load(model_dir)
    np.testing.assert_array_equal(
        loaded.transform_cold_start(X_dev[:5]),
        retriever.transform_cold_start(X_dev[:5]),
    )

    # 1. Tamper 1 byte inside the serialized joblib artifact -> must fail closed before joblib.load.
    joblib_path = model_dir / ENHANCED_MODEL_FILENAME
    original_bytes = joblib_path.read_bytes()
    tampered_bytes = bytearray(original_bytes)
    tampered_bytes[-1] ^= 0xFF
    joblib_path.write_bytes(bytes(tampered_bytes))
    with pytest.raises(ValueError, match="SHA-256 integrity verification failed"):
        EnhancedAudioRetriever.load(model_dir)

    # Restore joblib, then tamper metadata JSON hash -> must also fail closed.
    joblib_path.write_bytes(original_bytes)
    meta_path = model_dir / ENHANCED_META_FILENAME
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_doc["artifact_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 integrity verification failed"):
        EnhancedAudioRetriever.load(model_dir)

    # Remove .sha256 manifest -> must fail closed with FileNotFoundError.
    (model_dir / ENHANCED_SHA256_FILENAME).unlink()
    with pytest.raises(FileNotFoundError):
        EnhancedAudioRetriever.load(model_dir)


def test_local_knn_compactness_excludes_same_artist_clones() -> None:
    # Genre A has two tight pairs of identical same-artist tracks at orthogonal directions,
    # so different-artist 2-NN distance must equal 1.0 (not 0.0 from the same-artist clone!).
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],  # same artist 1 -> must be excluded
            [0.0, 1.0, 0.0],  # artist 2 -> cosine dist 1.0 from artist 1
            [0.0, 0.0, 1.0],  # artist 3 -> cosine dist 1.0 from artist 1
            [1.0, 0.0, 0.0],  # Genre B artist 10
            [0.99, 0.01, 0.0],  # Genre B artist 11
            [0.98, 0.02, 0.0],  # Genre B artist 12
        ],
        dtype=np.float64,
    )
    genres = np.array(["A", "A", "A", "A", "B", "B", "B"])
    artists = np.array([1, 1, 2, 3, 10, 11, 12])

    rows = _local_knn_compactness_table(
        audio_scaled=vecs,
        genres=genres,
        artist_ids=artists,
        k=2,
        resamples=100,
        seed=20261231,
    )
    by_genre = {r["genre"]: r for r in rows}
    assert by_genre["A"]["mean_local_10nn_cosine_dist"] == pytest.approx(1.0, abs=1e-12)
    assert by_genre["B"]["compactness_rank_local_10nn"] == 1
    assert by_genre["A"]["compactness_rank_local_10nn"] == 2
