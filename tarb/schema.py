"""Frozen SongDNA v1 54-feature specification and extraction settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

SCHEMA_VERSION = "songdna_v1"
EXPECTED_FEATURE_COUNT = 54

_PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata for a single ordered SongDNA feature."""

    index: int
    name: str
    group: str
    statistic: str
    unit: str
    description: str


def _build_feature_specs() -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []

    def add(name: str, group: str, statistic: str, unit: str, description: str) -> None:
        specs.append(
            FeatureSpec(
                index=len(specs),
                name=name,
                group=group,
                statistic=statistic,
                unit=unit,
                description=description,
            )
        )

    for i in range(13):
        add(
            name=f"mfcc_{i:02d}_mean",
            group="mfcc",
            statistic="mean",
            unit="cepstral_coeff",
            description=f"Mean across frames of MFCC coefficient {i} (0-indexed).",
        )
    for i in range(13):
        add(
            name=f"mfcc_{i:02d}_std",
            group="mfcc",
            statistic="std",
            unit="cepstral_coeff",
            description=f"Population standard deviation across frames of MFCC coefficient {i} (0-indexed).",
        )
    for i, pitch in enumerate(_PITCH_CLASSES):
        add(
            name=f"chroma_{i:02d}_mean",
            group="chroma",
            statistic="mean",
            unit="normalized_energy",
            description=f"Mean STFT chroma energy for pitch class {pitch} (index {i}).",
        )
    for i in range(7):
        add(
            name=f"spectral_contrast_{i:02d}_mean",
            group="spectral_contrast",
            statistic="mean",
            unit="dB",
            description=f"Mean spectral contrast in frequency subband {i} (6 octave bands + top band).",
        )

    add(
        name="spectral_centroid_mean",
        group="spectral_centroid",
        statistic="mean",
        unit="Hz",
        description="Mean spectral centroid across frames.",
    )
    add(
        name="spectral_centroid_std",
        group="spectral_centroid",
        statistic="std",
        unit="Hz",
        description="Population standard deviation of spectral centroid across frames.",
    )
    add(
        name="spectral_rolloff_mean",
        group="spectral_rolloff",
        statistic="mean",
        unit="Hz",
        description="Mean spectral rolloff frequency (85% energy threshold by default).",
    )
    add(
        name="spectral_rolloff_std",
        group="spectral_rolloff",
        statistic="std",
        unit="Hz",
        description="Population standard deviation of spectral rolloff frequency across frames.",
    )
    add(
        name="zcr_mean",
        group="zcr",
        statistic="mean",
        unit="fraction_per_frame",
        description="Mean time-domain zero-crossing rate per frame.",
    )
    add(
        name="zcr_std",
        group="zcr",
        statistic="std",
        unit="fraction_per_frame",
        description="Population standard deviation of time-domain zero-crossing rate across frames.",
    )
    add(
        name="rms_mean",
        group="rms",
        statistic="mean",
        unit="amplitude_rms",
        description="Mean time-domain root-mean-square frame energy (linear full-scale).",
    )
    add(
        name="rms_std",
        group="rms",
        statistic="std",
        unit="amplitude_rms",
        description="Population standard deviation of time-domain RMS frame energy.",
    )
    add(
        name="tempo_bpm",
        group="tempo",
        statistic="estimate",
        unit="BPM",
        description="Estimated global tempo in beats per minute via librosa beat tracking.",
    )

    feature_specs = tuple(specs)
    assert len(feature_specs) == EXPECTED_FEATURE_COUNT
    return feature_specs


FEATURE_SPECS: tuple[FeatureSpec, ...] = _build_feature_specs()
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)


@dataclass(frozen=True)
class ExtractionSettings:
    """Explicit, hashable acoustic feature extraction settings."""

    sample_rate: int = 22050
    mono: bool = True
    res_type: str = "soxr_hq"
    excerpt_offset_s: float = 0.0
    excerpt_duration_s: float = 30.0
    n_fft: int = 2048
    hop_length: int = 512
    center: bool = True
    roll_percent: float = 0.85
    n_mfcc: int = 13
    n_chroma: int = 12
    n_contrast_bands: int = 6
    contrast_fmin_hz: float = 200.0
    min_duration_s: float = 5.0
    min_rms_threshold: float = 1e-5
    std_ddof: int = 0

    def __post_init__(self) -> None:
        float_fields = (
            ("excerpt_offset_s", self.excerpt_offset_s),
            ("excerpt_duration_s", self.excerpt_duration_s),
            ("roll_percent", self.roll_percent),
            ("contrast_fmin_hz", self.contrast_fmin_hz),
            ("min_duration_s", self.min_duration_s),
            ("min_rms_threshold", self.min_rms_threshold),
        )
        for field_name, field_val in float_fields:
            if not math.isfinite(field_val):
                raise ValueError(f"{field_name} must be finite")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not self.mono:
            raise ValueError("songdna_v1 requires mono=True")
        if self.excerpt_offset_s < 0.0:
            raise ValueError("excerpt_offset_s must be non-negative")
        if self.excerpt_duration_s <= 0.0:
            raise ValueError("excerpt_duration_s must be positive")
        if self.min_duration_s <= 0.0 or self.min_duration_s > self.excerpt_duration_s:
            raise ValueError("min_duration_s must be in (0, excerpt_duration_s]")
        if self.n_fft <= 0 or self.hop_length <= 0:
            raise ValueError("n_fft and hop_length must be positive")
        if not (0.0 < self.roll_percent <= 1.0):
            raise ValueError("roll_percent must be in (0, 1]")
        if self.n_mfcc != 13 or self.n_chroma != 12 or self.n_contrast_bands != 6:
            raise ValueError(
                "songdna_v1 requires n_mfcc=13, n_chroma=12, n_contrast_bands=6 (54 features)"
            )
        if self.contrast_fmin_hz <= 0.0:
            raise ValueError("contrast_fmin_hz must be positive")
        if self.min_rms_threshold <= 0.0:
            raise ValueError("min_rms_threshold must be positive")
        if self.std_ddof not in (0, 1):
            raise ValueError("std_ddof must be 0 or 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "settings": self.to_dict(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def settings_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def build_schema_document(settings: ExtractionSettings | None = None) -> dict[str, Any]:
    """Build the complete JSON-serializable SongDNA schema specification."""
    cfg = settings or ExtractionSettings()
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_count": EXPECTED_FEATURE_COUNT,
        "settings_hash": cfg.settings_hash(),
        "settings": cfg.to_dict(),
        "excerpt_rule": (
            f"Decode audio starting at {cfg.excerpt_offset_s}s for up to "
            f"{cfg.excerpt_duration_s}s, mix to mono={cfg.mono}, resample to "
            f"{cfg.sample_rate} Hz using {cfg.res_type}, and truncate to at most "
            f"{int(round(cfg.excerpt_duration_s * cfg.sample_rate))} samples. "
            f"Clips shorter than {cfg.min_duration_s}s are rejected; clips in "
            f"[{cfg.min_duration_s}s, {cfg.excerpt_duration_s}s] are accepted with "
            "their actual analyzed duration recorded."
        ),
        "edge_case_policy": {
            "missing_file": "Reject with reason 'file_not_found' if the audio file does not exist.",
            "unreadable_file": "Reject with reason 'read_error: <ExceptionType>: <message>' if reading bytes for hashing fails.",
            "short_audio": f"Reject with reason 'audio_too_short: <duration>s < {cfg.min_duration_s:.3f}s' if analyzed_duration_s < {cfg.min_duration_s}.",
            "silent_audio": f"Reject with reason 'audio_silent: rms=<val> < {cfg.min_rms_threshold:.3e}' if overall waveform RMS < {cfg.min_rms_threshold}.",
            "unreadable_audio": "Reject with reason 'decode_error: <ExceptionType>: <message>'; never substitute zeros or precomputed features.",
            "feature_failure": "Reject with reason 'feature_error: <ExceptionType>: <message>' if acoustic feature computation raises an error.",
            "non_finite_values": "Reject with reason 'non_finite_audio' or 'non_finite_features' if any waveform sample or feature is NaN/Inf.",
        },
        "retrieval_tie_rule": (
            "Exact float64 cosine distance d(q, c) = clamp(1 - (q.c)/(||q||*||c||), 0, 2); "
            "exclude query_track_id and any explicitly excluded IDs before ranking; "
            "sort remaining candidates by (cosine_distance ASC, track_id ASC)."
        ),
        "features": [asdict(spec) for spec in FEATURE_SPECS],
    }
