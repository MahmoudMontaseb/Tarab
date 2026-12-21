"""Focused tests for SongDNA v1 schema and raw audio feature extraction."""

from __future__ import annotations

import json
import math
from pathlib import Path

import librosa
import numpy as np
import pytest
import soundfile as sf

from tarb.features import decode_audio_excerpt, extract_songdna
from tarb.schema import (
    EXPECTED_FEATURE_COUNT,
    ExtractionSettings,
    FEATURE_NAMES,
    FEATURE_SPECS,
    build_schema_document,
)


def _write_tone_wav(
    path: Path,
    duration_s: float = 6.0,
    sr: int = 44100,
    amplitude: float = 0.25,
    stereo: bool = True,
) -> Path:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float32) / sr
    envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)
    mono = amplitude * envelope * (
        0.6 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 1320.0 * t)
    )
    mono = mono.astype(np.float32)
    data = np.stack([mono, mono * 0.8], axis=1) if stereo else mono
    sf.write(str(path), data, sr, subtype="FLOAT")
    return path


def test_schema_defines_54_ordered_features_matches_frozen_json_and_rejects_nonfinite_settings() -> None:
    assert len(FEATURE_NAMES) == EXPECTED_FEATURE_COUNT == 54
    assert len(set(FEATURE_NAMES)) == 54
    assert [spec.index for spec in FEATURE_SPECS] == list(range(54))

    groups = [spec.group for spec in FEATURE_SPECS]
    assert groups.count("mfcc") == 26
    assert groups.count("chroma") == 12
    assert groups.count("spectral_contrast") == 7
    assert groups.count("spectral_centroid") == 2
    assert groups.count("spectral_rolloff") == 2
    assert groups.count("zcr") == 2
    assert groups.count("rms") == 2
    assert groups.count("tempo") == 1

    base = ExtractionSettings()
    assert base.settings_hash() != ExtractionSettings(hop_length=1024).settings_hash()

    frozen_path = Path(__file__).resolve().parents[1] / "schema" / "songdna_v1.json"
    assert json.loads(frozen_path.read_text(encoding="utf-8")) == build_schema_document(base)

    with pytest.raises(ValueError, match="finite"):
        ExtractionSettings(excerpt_duration_s=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        ExtractionSettings(min_rms_threshold=float("inf"))
    with pytest.raises(ValueError, match="mono=True"):
        ExtractionSettings(mono=False)


def test_valid_audio_extracts_54_finite_features_matching_independent_rms(tmp_path: Path) -> None:
    wav_path = _write_tone_wav(tmp_path / "tone.wav", duration_s=6.0, sr=44100, stereo=True)
    settings = ExtractionSettings()

    result = extract_songdna(wav_path, settings=settings)

    assert result.ok is True
    assert result.reject_reason is None
    assert result.features is not None
    assert len(result.features) == 54
    assert all(math.isfinite(v) for v in result.features)
    assert result.source_sample_rate == 44100
    assert result.analyzed_duration_s == pytest.approx(6.0, abs=1e-2)

    raw, native_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = raw.mean(axis=1, dtype=np.float32)
    resampled = librosa.resample(
        mono, orig_sr=native_sr, target_sr=settings.sample_rate, res_type=settings.res_type
    )
    padded = np.pad(resampled, (settings.n_fft // 2, settings.n_fft // 2), mode="constant")
    n_frames = 1 + (len(padded) - settings.n_fft) // settings.hop_length
    rms_frames = [
        math.sqrt(
            float(
                np.mean(padded[i * settings.hop_length : i * settings.hop_length + settings.n_fft] ** 2)
            )
        )
        for i in range(n_frames)
    ]
    independent_rms_mean = float(np.mean(rms_frames))

    assert result.as_feature_dict()["rms_mean"] == pytest.approx(
        independent_rms_mean, rel=1e-5, abs=1e-7
    )


def test_long_audio_is_truncated_to_configured_excerpt_duration(tmp_path: Path) -> None:
    wav_path = _write_tone_wav(tmp_path / "long.wav", duration_s=8.0, sr=22050, stereo=False)
    settings = ExtractionSettings(excerpt_duration_s=5.5, min_duration_s=5.0)
    waveform, _ = decode_audio_excerpt(wav_path, settings)
    assert waveform.shape[0] == int(round(5.5 * settings.sample_rate))


@pytest.mark.parametrize(
    ("case_name", "expected_prefix"),
    [
        ("missing", "file_not_found"),
        ("corrupt", "decode_error:"),
        ("short", "audio_too_short:"),
        ("silent", "audio_silent:"),
        ("non_finite", "non_finite_audio"),
    ],
)
def test_invalid_audio_is_rejected_with_documented_reason(
    tmp_path: Path, case_name: str, expected_prefix: str
) -> None:
    if case_name == "missing":
        target = tmp_path / "does_not_exist.mp3"
    elif case_name == "corrupt":
        target = tmp_path / "corrupt.mp3"
        target.write_bytes(b"not-a-valid-audio-stream-1234567890")
    elif case_name == "short":
        target = _write_tone_wav(tmp_path / "short.wav", duration_s=1.5, sr=22050, stereo=False)
    elif case_name == "silent":
        target = _write_tone_wav(
            tmp_path / "silent.wav", duration_s=6.0, sr=22050, amplitude=0.0, stereo=False
        )
    else:
        target = tmp_path / "nan.wav"
        y = np.full(int(6.0 * 22050), 0.1, dtype=np.float32)
        y[100] = np.nan
        sf.write(str(target), y, 22050, subtype="FLOAT")

    result = extract_songdna(target, settings=ExtractionSettings())

    assert result.ok is False
    assert result.features is None
    assert result.reject_reason is not None
    assert result.reject_reason.startswith(expected_prefix)
