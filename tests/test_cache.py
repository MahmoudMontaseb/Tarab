"""Focused tests for the resumable SQLite SongDNA feature cache."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import numpy as np
import soundfile as sf

from tarb.cache import FeatureCache
from tarb.schema import ExtractionSettings


def _write_wav(path: Path, freq_hz: float = 261.63) -> Path:
    sr = 22050
    t = np.arange(int(6.0 * sr), dtype=np.float32) / sr
    y = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), y, sr, subtype="FLOAT")
    return path


def test_cache_reuses_entry_after_reopen_and_invalidates_on_setting_or_byte_change(
    tmp_path: Path,
) -> None:
    audio_path = _write_wav(tmp_path / "track.wav", freq_hz=261.63)
    db_path = tmp_path / "cache.sqlite"
    base_settings = ExtractionSettings(hop_length=512)

    with FeatureCache(db_path) as cache:
        cold_result, cold_hit = cache.get_or_extract(101, audio_path, base_settings)
    assert cold_hit is False
    assert cold_result.ok is True

    with FeatureCache(db_path) as cache:
        warm_result, warm_hit = cache.get_or_extract(101, audio_path, base_settings)
        assert warm_hit is True
        assert warm_result.features == cold_result.features

        changed_settings = ExtractionSettings(hop_length=1024)
        new_settings_result, new_settings_hit = cache.get_or_extract(
            101, audio_path, changed_settings
        )
        assert new_settings_hit is False
        assert new_settings_result.ok is True

    _write_wav(audio_path, freq_hz=523.25)
    with FeatureCache(db_path) as cache:
        modified_result, modified_hit = cache.get_or_extract(101, audio_path, base_settings)
        assert modified_hit is False
        assert modified_result.ok is True
        assert modified_result.audio_sha256 != cold_result.audio_sha256


def test_cache_reuses_rejected_entry_and_recovers_from_corrupted_payload(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "bad.mp3"
    corrupt_path.write_bytes(b"corrupt-audio-stream")
    valid_path = _write_wav(tmp_path / "good.wav")
    db_path = tmp_path / "cache.sqlite"
    settings = ExtractionSettings()

    with FeatureCache(db_path) as cache:
        rej_cold, rej_cold_hit = cache.get_or_extract(9, corrupt_path, settings)
        rej_warm, rej_warm_hit = cache.get_or_extract(9, corrupt_path, settings)
        assert rej_cold.ok is False and rej_cold_hit is False
        assert rej_warm.ok is False and rej_warm_hit is True
        assert rej_warm.reject_reason == rej_cold.reject_reason

        first, hit = cache.get_or_extract(7, valid_path, settings)
        assert hit is False and first.ok is True

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE feature_cache SET features_json = ? WHERE track_id = 7",
        (json.dumps([1.0, 2.0, 3.0]),),
    )
    conn.commit()
    conn.close()

    with FeatureCache(db_path) as cache:
        recovered, recovered_hit = cache.get_or_extract(7, valid_path, settings)
        assert recovered_hit is False
        assert recovered.ok is True
        assert recovered.features == first.features
