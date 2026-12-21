"""Focused tests for AudioPreprocessor and exact CosineKNNIndex."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tarb.retrieval import AudioPreprocessor, CosineKNNIndex
from tarb.schema import FEATURE_NAMES


def test_preprocessor_keeps_fit_and_transform_separate_and_validates_loaded_schema(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    dev_X = rng.normal(loc=10.0, scale=2.0, size=(12, 54))
    dev_X[:, 0] = 5.0
    test_X = rng.normal(loc=25.0, scale=4.0, size=(4, 54))
    test_X[:, 0] = 9.0

    scaler = AudioPreprocessor(feature_names=FEATURE_NAMES)
    with pytest.raises(RuntimeError):
        scaler.transform(test_X)

    scaler.fit(dev_X)
    dev_scaled = scaler.transform(dev_X)
    test_scaled = scaler.transform(test_X)

    assert dev_scaled[:, 0] == pytest.approx(np.zeros(12))
    assert test_scaled[:, 0] == pytest.approx(np.full(4, 4.0))
    assert np.mean(test_scaled[:, 1:]) > 5.0

    scaler_path = tmp_path / "scaler.json"
    scaler.save(scaler_path)
    reloaded = AudioPreprocessor.load(scaler_path)
    assert reloaded.transform(test_X) == pytest.approx(test_scaled)

    # Reordered feature_names must fail schema-order check on load.
    payload = json.loads(scaler_path.read_text(encoding="utf-8"))
    payload["feature_names"] = list(reversed(payload["feature_names"]))
    reordered_path = tmp_path / "reordered.json"
    reordered_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema order"):
        AudioPreprocessor.load(reordered_path)


def test_cosine_knn_excludes_query_id_and_extra_ids_under_ties_with_deterministic_order() -> None:
    identical = np.array([1.0, 2.0, -0.5, 0.25], dtype=np.float64)
    near = np.array([1.0, 1.9, -0.4, 0.25], dtype=np.float64)
    zero_vec = np.zeros(4, dtype=np.float64)
    opposite = -identical

    track_ids = [90, 50, 10, 30, 70, 5, 100, 200]
    vectors = np.vstack(
        [identical, identical, identical, identical, identical, near, zero_vec, opposite]
    )
    index = CosineKNNIndex(track_ids=track_ids, vectors=vectors)

    neighbors = index.query_by_id(track_id=50, k=6, exclude_track_ids=[30])

    returned_ids = [n.track_id for n in neighbors]
    assert 50 not in returned_ids
    assert 30 not in returned_ids
    assert returned_ids == [10, 70, 90, 5, 100, 200]
    assert all(n.cosine_distance == pytest.approx(0.0, abs=1e-15) for n in neighbors[:3])
    assert neighbors[4].cosine_distance == pytest.approx(1.0, abs=1e-15)
    assert neighbors[5].cosine_distance == pytest.approx(2.0, abs=1e-15)

    # Zero-norm query assigns distance 1.0 to all candidates and breaks ties by ascending ID.
    zero_query_results = index.query_by_vector(zero_vec, k=3)
    assert [r.track_id for r in zero_query_results] == [5, 10, 30]
    assert all(r.cosine_distance == pytest.approx(1.0) for r in zero_query_results)


def test_cosine_knn_matches_independent_formula_and_supports_unseen_audio_only_query() -> None:
    rng = np.random.default_rng(123)
    track_ids = [1001, 1002, 1003, 1004, 1005, 1006]
    vectors = rng.normal(size=(6, 54))
    unseen_query = rng.normal(size=(54,))

    index = CosineKNNIndex(track_ids=track_ids, vectors=vectors)
    results = index.query_by_vector(query_vector=unseen_query, k=4)

    q_norm = np.linalg.norm(unseen_query)
    expected = []
    for tid, vec in zip(track_ids, vectors, strict=True):
        dist = 1.0 - float(np.dot(unseen_query, vec) / (q_norm * np.linalg.norm(vec)))
        expected.append((dist, tid))
    expected.sort(key=lambda pair: (pair[0], pair[1]))

    assert [r.track_id for r in results] == [tid for _, tid in expected[:4]]
    assert [r.cosine_distance for r in results] == pytest.approx(
        [dist for dist, _ in expected[:4]], abs=1e-12
    )
