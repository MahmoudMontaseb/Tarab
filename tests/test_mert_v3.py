"""Focused unit tests for offline MERT-v1-330M (v3) retrieval and dashboard wiring."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pytest

from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.mert_v3 import (
    V3_EMBEDDINGS_FILENAME,
    V3_METRICS_FILENAME,
    load_v3_catalog_index,
    slice_waveform_into_5s_chunks,
)
from tests.test_dashboard import _setup_dashboard_fixtures


def test_load_v3_catalog_index_aligns_ids_reads_metrics_and_validates_inputs(
    tmp_path: Path,
) -> None:
    v3_dir = tmp_path / "models_v3"
    v3_dir.mkdir()

    # Deliberately out of order + extra track_id not in catalog
    np.savez_compressed(
        v3_dir / V3_EMBEDDINGS_FILENAME,
        track_ids=np.array([30, 10, 999, 20], dtype=np.int64),
        embeddings=np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.98, 0.2, 0.0],
            ],
            dtype=np.float32,
        ),
    )
    (v3_dir / V3_METRICS_FILENAME).write_text(
        json.dumps(
            {
                "backbone": "m-a-p/MERT-v1-330M",
                "proj_dim": 3,
                "v3_mert_supervised": {
                    "exclude_same_artist": {"precision_at_10": 0.48925},
                    "include_same_artist": {"precision_at_10": 0.554125},
                },
            }
        ),
        encoding="utf-8",
    )

    index, meta = load_v3_catalog_index(v3_dir, catalog_track_ids=[10, 20, 30])
    assert index.track_ids == (10, 20, 30)
    assert meta["indexed_tracks"] == 3
    assert meta["proj_dim"] == 3
    assert meta["test_p10_excl_artist"] == pytest.approx(0.48925)

    neighbors = index.query_by_id(10, k=2)
    assert [n.track_id for n in neighbors] == [20, 30]

    # Non-finite embeddings must fail closed
    bad_dir = tmp_path / "bad_v3"
    bad_dir.mkdir()
    np.savez(
        bad_dir / V3_EMBEDDINGS_FILENAME,
        track_ids=np.array([10], dtype=np.int64),
        embeddings=np.array([[np.nan, 0.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_v3_catalog_index(bad_dir, catalog_track_ids=[10])


def test_slice_waveform_into_5s_chunks_handles_short_exact_trailing_and_long() -> None:
    sr = 24000
    chunk_len = 5 * sr

    short_chunks = slice_waveform_into_5s_chunks(np.ones(2 * sr, dtype=np.float32))
    assert len(short_chunks) == 1
    assert short_chunks[0].shape == (chunk_len,)
    assert float(short_chunks[0][-1]) == 0.0

    exact_30s = slice_waveform_into_5s_chunks(np.ones(30 * sr, dtype=np.float32))
    assert len(exact_30s) == 6
    assert all(c.shape == (chunk_len,) for c in exact_30s)

    # 29.8s yields 5 full chunks + 1 trailing unpadded 5s window (6 chunks total)
    fma_like = slice_waveform_into_5s_chunks(np.ones(int(29.8 * sr), dtype=np.float32))
    assert len(fma_like) == 6
    assert all(c.shape == (chunk_len,) for c in fma_like)

    # Clips longer than 30s are truncated to 30s (6 chunks)
    long_45s = slice_waveform_into_5s_chunks(np.ones(45 * sr, dtype=np.float32))
    assert len(long_45s) == 6


def test_dashboard_serves_v3_mert_mode_offline_and_exposes_ui_pill(tmp_path: Path) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    v3_dir = tmp_path / "models_v3"
    v3_dir.mkdir()
    np.savez_compressed(
        v3_dir / V3_EMBEDDINGS_FILENAME,
        track_ids=np.array([10, 20, 30], dtype=np.int64),
        embeddings=np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.99, 0.1, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )

    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        v3_model_dir=v3_dir,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/catalog?limit=10", timeout=5) as resp:
            cat = json.loads(resp.read().decode("utf-8"))
        assert cat["v3_model_ready"] is True
        assert "v3_mert" in cat["available_modes"]

        with urllib.request.urlopen(
            f"{base}/api/query?track_id=10&mode=v3_mert&k=2", timeout=5
        ) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["mode"] == "v3_mert"
        assert payload["v3_model_ready"] is True
        assert [n["track_id"] for n in payload["neighbors"]] == [20, 30]

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            csp = resp.headers.get("Content-Security-Policy", "")
        assert 'value="v3_mert"' in html
        assert "v3 MERT" in html
        assert "default-src 'self'" in csp
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_shipped_models_v3_artifacts_load_cleanly_when_present() -> None:
    repo_models_v3 = Path(__file__).resolve().parent.parent / "models_v3"
    if not (repo_models_v3 / V3_EMBEDDINGS_FILENAME).is_file():
        pytest.skip("models_v3 artifacts not present in repo")

    with np.load(repo_models_v3 / V3_EMBEDDINGS_FILENAME) as archive:
        sample_ids = archive["track_ids"][:100].tolist()

    index, meta = load_v3_catalog_index(repo_models_v3, catalog_track_ids=sample_ids)
    assert len(index) == 100
    assert meta["proj_dim"] == 256
    neighbors = index.query_by_id(sample_ids[0], k=5)
    assert len(neighbors) == 5
    assert all(n.track_id != sample_ids[0] for n in neighbors)
