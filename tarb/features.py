"""Audio decoding and 54-feature SongDNA extraction from raw audio files."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from tarb.schema import EXPECTED_FEATURE_COUNT, ExtractionSettings, FEATURE_NAMES


@dataclass(frozen=True)
class ExtractionResult:
    """Outcome of extracting SongDNA features for one audio file."""

    ok: bool
    audio_sha256: str
    features: tuple[float, ...] | None = None
    analyzed_duration_s: float | None = None
    source_sample_rate: int | None = None
    reject_reason: str | None = None

    def as_feature_dict(self) -> dict[str, float]:
        if not self.ok or self.features is None:
            raise ValueError("Cannot build feature dict for a rejected extraction result")
        return dict(zip(FEATURE_NAMES, self.features, strict=True))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 of a file without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def decode_audio_excerpt(
    audio_path: Path,
    settings: ExtractionSettings,
) -> tuple[np.ndarray, int]:
    """Decode an audio excerpt directly via soundfile and resample if needed."""
    with sf.SoundFile(str(audio_path), mode="r") as sound:
        source_sr = int(sound.samplerate)
        if source_sr <= 0:
            raise ValueError(f"Invalid source sample rate: {source_sr}")

        start_frame = int(round(settings.excerpt_offset_s * source_sr))
        if start_frame > 0:
            sound.seek(start_frame)

        max_native_frames = int(round(settings.excerpt_duration_s * source_sr))
        audio = sound.read(frames=max_native_frames, dtype="float32", always_2d=True)

    if audio.size == 0:
        return np.empty(0, dtype=np.float32), source_sr

    mono_waveform = np.mean(audio, axis=1, dtype=np.float32)

    if source_sr != settings.sample_rate:
        mono_waveform = librosa.resample(
            mono_waveform,
            orig_sr=source_sr,
            target_sr=settings.sample_rate,
            res_type=settings.res_type,
        ).astype(np.float32, copy=False)

    max_target_samples = int(round(settings.excerpt_duration_s * settings.sample_rate))
    if mono_waveform.shape[0] > max_target_samples:
        mono_waveform = mono_waveform[:max_target_samples]

    return np.ascontiguousarray(mono_waveform, dtype=np.float32), source_sr


def _compute_spectral_block(
    y: np.ndarray, settings: ExtractionSettings
) -> list[float]:
    sr = settings.sample_rate
    n_fft = settings.n_fft
    hop = settings.hop_length
    ddof = settings.std_ddof

    stft_mag = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop, center=settings.center))
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=settings.n_mfcc, n_fft=n_fft, hop_length=hop, center=settings.center
    )
    chroma = librosa.feature.chroma_stft(
        S=stft_mag**2, sr=sr, n_fft=n_fft, hop_length=hop, n_chroma=settings.n_chroma
    )
    contrast = librosa.feature.spectral_contrast(
        S=stft_mag,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        fmin=settings.contrast_fmin_hz,
        n_bands=settings.n_contrast_bands,
    )
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    rolloff = librosa.feature.spectral_rolloff(
        S=stft_mag, sr=sr, n_fft=n_fft, hop_length=hop, roll_percent=settings.roll_percent
    )[0]

    return [
        *[float(v) for v in np.mean(mfcc, axis=1)],
        *[float(v) for v in np.std(mfcc, axis=1, ddof=ddof)],
        *[float(v) for v in np.mean(chroma, axis=1)],
        *[float(v) for v in np.mean(contrast, axis=1)],
        float(np.mean(centroid)),
        float(np.std(centroid, ddof=ddof)),
        float(np.mean(rolloff)),
        float(np.std(rolloff, ddof=ddof)),
    ]


def _compute_time_and_tempo_block(
    y: np.ndarray, settings: ExtractionSettings
) -> list[float]:
    ddof = settings.std_ddof
    zcr = librosa.feature.zero_crossing_rate(
        y=y, frame_length=settings.n_fft, hop_length=settings.hop_length, center=settings.center
    )[0]
    rms = librosa.feature.rms(
        y=y, frame_length=settings.n_fft, hop_length=settings.hop_length, center=settings.center
    )[0]
    tempo_raw, _ = librosa.beat.beat_track(
        y=y, sr=settings.sample_rate, hop_length=settings.hop_length
    )
    tempo_bpm = float(np.asarray(tempo_raw, dtype=np.float64).reshape(-1)[0])
    return [
        float(np.mean(zcr)),
        float(np.std(zcr, ddof=ddof)),
        float(np.mean(rms)),
        float(np.std(rms, ddof=ddof)),
        tempo_bpm,
    ]


def compute_songdna_from_waveform(
    y: np.ndarray,
    settings: ExtractionSettings,
) -> tuple[float, ...]:
    """Compute the 54 ordered SongDNA features from a validated 1-D waveform."""
    values = _compute_spectral_block(y, settings) + _compute_time_and_tempo_block(y, settings)
    if len(values) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, produced {len(values)}"
        )
    return tuple(values)


def _validate_waveform(y: np.ndarray, cfg: ExtractionSettings) -> tuple[float, str | None]:
    """Return `(analyzed_duration_s, reject_reason_or_none)` for a decoded waveform."""
    analyzed_duration_s = float(y.shape[0] / cfg.sample_rate)
    if y.size == 0 or analyzed_duration_s < cfg.min_duration_s:
        return (
            analyzed_duration_s,
            f"audio_too_short: {analyzed_duration_s:.3f}s < {cfg.min_duration_s:.3f}s",
        )
    if not bool(np.all(np.isfinite(y))):
        return analyzed_duration_s, "non_finite_audio"
    overall_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    if not math.isfinite(overall_rms) or overall_rms < cfg.min_rms_threshold:
        return (
            analyzed_duration_s,
            f"audio_silent: rms={overall_rms:.3e} < {cfg.min_rms_threshold:.3e}",
        )
    return analyzed_duration_s, None


def extract_songdna(
    audio_path: Path,
    settings: ExtractionSettings | None = None,
    audio_sha256: str | None = None,
) -> ExtractionResult:
    """Decode an audio file, enforce quality gates, and return 54 finite features."""
    cfg = settings or ExtractionSettings()
    path = Path(audio_path)

    if not path.is_file():
        return ExtractionResult(ok=False, audio_sha256="", reject_reason="file_not_found")

    try:
        file_hash = audio_sha256 or sha256_file(path)
    except OSError as exc:
        return ExtractionResult(
            ok=False, audio_sha256="", reject_reason=f"read_error: {type(exc).__name__}: {exc}"
        )

    try:
        waveform, source_sr = decode_audio_excerpt(path, cfg)
    except (sf.SoundFileError, OSError, ValueError, RuntimeError) as exc:
        return ExtractionResult(
            ok=False,
            audio_sha256=file_hash,
            reject_reason=f"decode_error: {type(exc).__name__}: {exc}",
        )

    analyzed_duration_s, reject_reason = _validate_waveform(waveform, cfg)
    if reject_reason is not None:
        return ExtractionResult(
            ok=False,
            audio_sha256=file_hash,
            analyzed_duration_s=analyzed_duration_s,
            source_sample_rate=source_sr,
            reject_reason=reject_reason,
        )

    try:
        features = compute_songdna_from_waveform(waveform, cfg)
    except (ValueError, RuntimeError, librosa.util.exceptions.ParameterError) as exc:
        return ExtractionResult(
            ok=False,
            audio_sha256=file_hash,
            analyzed_duration_s=analyzed_duration_s,
            source_sample_rate=source_sr,
            reject_reason=f"feature_error: {type(exc).__name__}: {exc}",
        )

    if not all(math.isfinite(v) for v in features):
        return ExtractionResult(
            ok=False,
            audio_sha256=file_hash,
            analyzed_duration_s=analyzed_duration_s,
            source_sample_rate=source_sr,
            reject_reason="non_finite_features",
        )

    return ExtractionResult(
        ok=True,
        audio_sha256=file_hash,
        features=features,
        analyzed_duration_s=analyzed_duration_s,
        source_sample_rate=source_sr,
        reject_reason=None,
    )
