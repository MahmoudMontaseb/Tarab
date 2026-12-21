"""FMA archive verification, safe zip extraction, metadata loading, and pilot selection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import stat
import urllib.request
import zipfile

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ArchiveSpec:
    """Published official FMA archive metadata."""

    filename: str
    url: str
    sha1: str
    min_free_bytes: int


FMA_ARCHIVES: dict[str, ArchiveSpec] = {
    "fma_metadata.zip": ArchiveSpec(
        filename="fma_metadata.zip",
        url="https://os.unil.cloud.switch.ch/fma/fma_metadata.zip",
        sha1="f0df49ffe5f2a6008d7dc83c6915b31835dfe733",
        min_free_bytes=1 * 1024**3,
    ),
    "fma_small.zip": ArchiveSpec(
        filename="fma_small.zip",
        url="https://os.unil.cloud.switch.ch/fma/fma_small.zip",
        sha1="ade154f733639d52e35e32f5593efe5be76c6d70",
        min_free_bytes=16 * 1024**3,
    ),
}

# Only extract metadata files we actually use (never extract features.csv or echonest.csv).
ALLOWED_METADATA_MEMBERS: frozenset[str] = frozenset(
    {
        "fma_metadata/tracks.csv",
        "fma_metadata/genres.csv",
        "fma_metadata/README.txt",
        "fma_metadata/checksums",
    }
)

FMA_CITATION = (
    "Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). "
    "FMA: A Dataset for Music Analysis. In Proceedings of the 18th International "
    "Society for Music Information Retrieval Conference (ISMIR 2017). "
    "Metadata licensed under CC BY 4.0; audio tracks distributed under their "
    "respective Creative Commons licenses chosen by the artists."
)


def sha1_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute hex SHA-1 digest of a file via streaming reads."""
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_disk_space(target_dir: Path, required_bytes: int) -> int:
    """Verify sufficient free disk space; returns free bytes or raises OSError."""
    check_path = Path(target_dir)
    check_path.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(check_path).free
    if free_bytes < required_bytes:
        raise OSError(
            f"Insufficient disk space at {check_path}: "
            f"{free_bytes / 1024**3:.2f} GiB free, need {required_bytes / 1024**3:.2f} GiB"
        )
    return free_bytes


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent protocol downgrade from HTTPS to HTTP on redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if not newurl.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS redirect target: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get_archive_spec(archive_name: str) -> ArchiveSpec:
    if archive_name not in FMA_ARCHIVES:
        raise ValueError(f"Unsupported archive: {archive_name!r}")
    return FMA_ARCHIVES[archive_name]


def verify_existing_archive(archive_name: str, archives_dir: Path) -> tuple[Path, str]:
    """Require an already-downloaded archive to exist and match its official SHA-1."""
    spec = _get_archive_spec(archive_name)
    dest_path = Path(archives_dir) / spec.filename
    if not dest_path.is_file():
        raise FileNotFoundError(f"Verified archive not found: {dest_path}")
    actual_sha1 = sha1_file(dest_path)
    if actual_sha1 != spec.sha1:
        raise ValueError(
            f"Checksum mismatch for {dest_path}: got {actual_sha1}, expected {spec.sha1}"
        )
    return dest_path, actual_sha1


def ensure_verified_archive(archive_name: str, archives_dir: Path) -> tuple[Path, str, bool]:
    """Reuse a verified FMA archive if present, otherwise download and verify SHA-1.

    Returns `(archive_path, sha1_hex, reused_existing)`.
    """
    spec = _get_archive_spec(archive_name)
    dest_dir = Path(archives_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / spec.filename

    if dest_path.is_file() and sha1_file(dest_path) == spec.sha1:
        return dest_path, spec.sha1, True

    check_disk_space(dest_dir, spec.min_free_bytes)
    if not spec.url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS archive URL: {spec.url}")

    part_path = dest_dir / f"{spec.filename}.part"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    req = urllib.request.Request(spec.url, headers={"User-Agent": "TARB/0.1"})
    digest = hashlib.sha1()
    try:
        with opener.open(req, timeout=60) as response, part_path.open("wb") as handle:
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    actual_sha1 = digest.hexdigest()
    if actual_sha1 != spec.sha1:
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded {spec.filename} failed SHA-1 check: "
            f"got {actual_sha1}, expected {spec.sha1}"
        )

    part_path.replace(dest_path)
    return dest_path, actual_sha1, False


def _validate_zip_member(member: zipfile.ZipInfo, dest_root: Path) -> Path:
    """Validate a zip entry against Zip Slip, UNC/backslash paths, and symlinks."""
    mode = member.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"Refusing symlink member in archive: {member.filename!r}")

    name = member.filename
    if "\\" in name or "\x00" in name:
        raise ValueError(f"Unsafe archive member path: {name!r}")

    posix_path = PurePosixPath(name)
    if not posix_path.parts or posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(f"Unsafe archive member path: {name!r}")
    if any(":" in part for part in posix_path.parts):
        raise ValueError(f"Drive-prefixed archive member path: {name!r}")

    resolved_root = dest_root.resolve()
    target = (resolved_root / Path(*posix_path.parts)).resolve()
    if target == resolved_root or not target.is_relative_to(resolved_root):
        raise ValueError(f"Archive member escapes target directory: {name!r}")
    return target


def safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    allowed_members: frozenset[str] | None = None,
    max_total_bytes: int | None = None,
) -> dict[str, int]:
    """Safely extract zip archive entries with path-traversal, symlink, and size checks."""
    dest_root = Path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped_existing = 0
    skipped_filtered = 0
    total_bytes_written = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                _validate_zip_member(member, dest_root)
                continue

            if allowed_members is not None and member.filename not in allowed_members:
                skipped_filtered += 1
                continue

            target = _validate_zip_member(member, dest_root)
            if target.is_file() and target.stat().st_size == member.file_size:
                skipped_existing += 1
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes_written += len(chunk)
                    if max_total_bytes is not None and total_bytes_written > max_total_bytes:
                        dst.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            f"Archive extraction exceeded max_total_bytes={max_total_bytes}"
                        )
                    dst.write(chunk)
            extracted += 1

    return {
        "extracted": extracted,
        "skipped_existing": skipped_existing,
        "skipped_filtered": skipped_filtered,
    }


def audio_path_for_track(track_id: int, audio_dir: Path) -> Path:
    """Resolve the FMA MP3 path for an integer track ID with traversal protection."""
    tid = int(track_id)
    if tid < 0 or tid > 999_999:
        raise ValueError(f"track_id out of valid FMA range [0, 999999]: {tid}")
    tid_str = f"{tid:06d}"
    base = Path(audio_dir).resolve()
    candidate = (base / tid_str[:3] / f"{tid_str}.mp3").resolve()
    if not candidate.is_relative_to(base):
        raise ValueError(f"Resolved audio path escapes audio_dir: {candidate}")
    return candidate


def load_fma_small_tracks(tracks_csv: Path) -> pd.DataFrame:
    """Load FMA-small track metadata from tracks.csv without listen counts."""
    raw = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    subset_col = ("set", "subset")
    genre_col = ("track", "genre_top")
    if subset_col not in raw.columns or genre_col not in raw.columns:
        raise ValueError("tracks.csv does not contain expected FMA multi-index columns")

    small = raw[(raw[subset_col] == "small") & raw[genre_col].notna()].copy()
    small.index = small.index.astype(int)

    def col_or_empty(col: tuple[str, str], default: object = "") -> pd.Series:
        if col in small.columns:
            return small[col]
        return pd.Series(default, index=small.index)

    tracks_meta = pd.DataFrame(
        {
            "genre": small[genre_col].astype(str),
            "title": col_or_empty(("track", "title")).fillna("").astype(str),
            "artist_id": pd.to_numeric(col_or_empty(("artist", "id"), np.nan), errors="coerce"),
            "artist_name": col_or_empty(("artist", "name")).fillna("").astype(str),
            "album_title": col_or_empty(("album", "title")).fillna("").astype(str),
            "duration_s": pd.to_numeric(
                col_or_empty(("track", "duration"), np.nan), errors="coerce"
            ),
            "license": col_or_empty(("track", "license")).fillna("").astype(str),
            "split": col_or_empty(("set", "split")).fillna("").astype(str),
        },
        index=small.index,
    )
    tracks_meta.index.name = "track_id"
    return tracks_meta.sort_index()


def build_stratified_candidate_queues(
    tracks_df: pd.DataFrame,
    seed: int,
) -> dict[str, list[int]]:
    """Build deterministic per-genre shuffled candidate queues for pilot sampling."""
    if "genre" not in tracks_df.columns:
        raise ValueError("tracks_df must contain a 'genre' column")
    rng = np.random.default_rng(int(seed))
    queues: dict[str, list[int]] = {}
    for genre in sorted(tracks_df["genre"].unique()):
        ids = sorted(int(tid) for tid in tracks_df.index[tracks_df["genre"] == genre])
        perm = rng.permutation(len(ids))
        queues[str(genre)] = [ids[int(i)] for i in perm]
    return queues
