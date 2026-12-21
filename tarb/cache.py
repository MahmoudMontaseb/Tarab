"""Crash-safe, resumable SQLite cache for SongDNA features.

Cache entries are keyed by `(audio_sha256, schema_version, settings_hash)` so
any change to audio bytes, schema version, or extraction settings invalidates
reuse automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

from tarb.features import ExtractionResult, extract_songdna, sha256_file
from tarb.schema import EXPECTED_FEATURE_COUNT, ExtractionSettings, SCHEMA_VERSION


@dataclass(frozen=True)
class CacheRecord:
    """Stored SongDNA cache entry."""

    track_id: int
    audio_sha256: str
    schema_version: str
    settings_hash: str
    status: str
    features: tuple[float, ...] | None
    analyzed_duration_s: float | None
    source_sample_rate: int | None
    reject_reason: str | None
    extracted_at_utc: str


def _parse_validated_features(features_json: object) -> tuple[float, ...] | None:
    if not isinstance(features_json, str):
        return None
    try:
        parsed = json.loads(features_json)
    except (json.JSONDecodeError, TypeError):
        return None
    if (
        not isinstance(parsed, list)
        or len(parsed) != EXPECTED_FEATURE_COUNT
        or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in parsed
        )
    ):
        return None
    return tuple(float(v) for v in parsed)


class FeatureCache:
    """SQLite-backed resumable feature cache."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feature_cache (
                audio_sha256 TEXT NOT NULL,
                schema_version TEXT NOT NULL,
                settings_hash TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                settings_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('ok', 'rejected')),
                reject_reason TEXT,
                analyzed_duration_s REAL,
                source_sample_rate INTEGER,
                features_json TEXT,
                extracted_at_utc TEXT NOT NULL,
                PRIMARY KEY (audio_sha256, schema_version, settings_hash)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> FeatureCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get(
        self,
        audio_sha256: str,
        settings: ExtractionSettings,
    ) -> CacheRecord | None:
        """Fetch a validated cache entry or return None on miss/corruption."""
        row = self._conn.execute(
            """
            SELECT track_id, audio_sha256, schema_version, settings_hash, status,
                   features_json, analyzed_duration_s, source_sample_rate,
                   reject_reason, extracted_at_utc
            FROM feature_cache
            WHERE audio_sha256 = ? AND schema_version = ? AND settings_hash = ?
            """,
            (audio_sha256, SCHEMA_VERSION, settings.settings_hash()),
        ).fetchone()
        if row is None:
            return None

        (
            track_id,
            sha,
            schema_ver,
            s_hash,
            status,
            features_json,
            duration_s,
            source_sr,
            reject_reason,
            extracted_at,
        ) = row

        features: tuple[float, ...] | None = None
        if status == "ok":
            features = _parse_validated_features(features_json)
            if features is None:
                return None

        return CacheRecord(
            track_id=int(track_id),
            audio_sha256=str(sha),
            schema_version=str(schema_ver),
            settings_hash=str(s_hash),
            status=str(status),
            features=features,
            analyzed_duration_s=None if duration_s is None else float(duration_s),
            source_sample_rate=None if source_sr is None else int(source_sr),
            reject_reason=None if reject_reason is None else str(reject_reason),
            extracted_at_utc=str(extracted_at),
        )

    def put(
        self,
        track_id: int,
        extraction: ExtractionResult,
        settings: ExtractionSettings,
    ) -> None:
        """Persist a single extraction result immediately for crash recovery."""
        if not extraction.audio_sha256:
            return
        if extraction.ok:
            if (
                extraction.features is None
                or len(extraction.features) != EXPECTED_FEATURE_COUNT
                or not all(math.isfinite(v) for v in extraction.features)
            ):
                raise ValueError("Cannot cache ok=True entry without 54 finite features")
            features_json: str | None = json.dumps(
                list(extraction.features), separators=(",", ":"), allow_nan=False
            )
            status = "ok"
        else:
            features_json = None
            status = "rejected"

        now_utc = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO feature_cache (
                audio_sha256, schema_version, settings_hash, track_id,
                settings_json, status, reject_reason, analyzed_duration_s,
                source_sample_rate, features_json, extracted_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                extraction.audio_sha256,
                SCHEMA_VERSION,
                settings.settings_hash(),
                int(track_id),
                settings.canonical_json(),
                status,
                extraction.reject_reason,
                extraction.analyzed_duration_s,
                extraction.source_sample_rate,
                features_json,
                now_utc,
            ),
        )
        self._conn.commit()

    def get_or_extract(
        self,
        track_id: int,
        audio_path: Path,
        settings: ExtractionSettings,
    ) -> tuple[ExtractionResult, bool]:
        """Return `(ExtractionResult, cache_hit)` for one track."""
        path = Path(audio_path)
        if not path.is_file():
            return (
                ExtractionResult(ok=False, audio_sha256="", reject_reason="file_not_found"),
                False,
            )

        try:
            file_hash = sha256_file(path)
        except OSError as exc:
            return (
                ExtractionResult(
                    ok=False,
                    audio_sha256="",
                    reject_reason=f"read_error: {type(exc).__name__}: {exc}",
                ),
                False,
            )

        cached = self.get(file_hash, settings)
        if cached is not None:
            return (
                ExtractionResult(
                    ok=(cached.status == "ok"),
                    audio_sha256=cached.audio_sha256,
                    features=cached.features,
                    analyzed_duration_s=cached.analyzed_duration_s,
                    source_sample_rate=cached.source_sample_rate,
                    reject_reason=cached.reject_reason,
                ),
                True,
            )

        extraction = extract_songdna(path, settings=settings, audio_sha256=file_hash)
        self.put(track_id=track_id, extraction=extraction, settings=settings)
        return extraction, False
