"""Focused tests for FMA archive safety, metadata loading, and deterministic pilot queues."""

from __future__ import annotations

from pathlib import Path
import stat
import urllib.request
import zipfile

import pytest

from tarb.dataset import (
    _HttpsOnlyRedirectHandler,
    audio_path_for_track,
    build_stratified_candidate_queues,
    load_fma_small_tracks,
    safe_extract_zip,
    verify_existing_archive,
)


@pytest.mark.parametrize(
    "unsafe_name",
    [
        "../escape.txt",
        "/etc/passwd",
        r"\\attacker.example\share\evil.txt",
        r"sub\..\escape.txt",
        "C:/Windows/evil.txt",
        ".",
    ],
)
def test_safe_extract_zip_rejects_unsafe_member_paths(tmp_path: Path, unsafe_name: str) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr(unsafe_name, "blocked")

    with pytest.raises(ValueError, match="archive member path|escapes target directory"):
        safe_extract_zip(evil_zip, tmp_path / "out")


def test_safe_extract_zip_rejects_symlinks_enforces_allowlist_and_size_cap(tmp_path: Path) -> None:
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("fma_small/link.mp3")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="symlink"):
        safe_extract_zip(sym_zip, tmp_path / "out_sym")

    good_zip = tmp_path / "meta.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("fma_metadata/tracks.csv", "0123456789")
        zf.writestr("fma_metadata/features.csv", "should_not_extract")

    with pytest.raises(ValueError, match="max_total_bytes"):
        safe_extract_zip(
            good_zip,
            tmp_path / "out_cap",
            allowed_members=frozenset({"fma_metadata/tracks.csv"}),
            max_total_bytes=4,
        )

    stats = safe_extract_zip(
        good_zip,
        tmp_path / "out_good",
        allowed_members=frozenset({"fma_metadata/tracks.csv"}),
    )
    assert stats == {"extracted": 1, "skipped_existing": 0, "skipped_filtered": 1}
    assert (tmp_path / "out_good" / "fma_metadata" / "tracks.csv").is_file()
    assert not (tmp_path / "out_good" / "fma_metadata" / "features.csv").exists()


def test_https_redirect_handler_blocks_downgrade_and_archive_checksum_is_verified(
    tmp_path: Path,
) -> None:
    handler = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://os.unil.cloud.switch.ch/fma/fma_metadata.zip")
    with pytest.raises(ValueError, match="non-HTTPS"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://example.com/downgraded.zip")

    bad_archive = tmp_path / "fma_metadata.zip"
    bad_archive.write_bytes(b"corrupted-zip-bytes")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_existing_archive("fma_metadata.zip", tmp_path)


def test_load_fma_small_tracks_filters_subset_excludes_listens_and_orders_queues(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "tracks.csv"
    csv_path.write_text(
        "\n".join(
            [
                ",set,set,track,track,track,track,track,artist,artist,album",
                ",subset,split,genre_top,title,duration,license,listens,id,name,title",
                "track_id,,,,,,,,,,",
                "2,small,training,Hip-Hop,Song A,30,CC BY 3.0,9999,10,Artist 1,Album 1",
                "5,small,training,Hip-Hop,Song B,30,CC BY-SA 4.0,50,11,Artist 2,Album 2",
                "10,small,test,Rock,Song C,30,CC BY 4.0,123,12,Artist 3,Album 3",
                "99,medium,training,Rock,Ignored,30,CC BY 4.0,500,13,Artist 4,Album 4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = load_fma_small_tracks(csv_path)

    assert list(df.index) == [2, 5, 10]
    assert "listens" not in df.columns
    assert df.loc[2, "license"] == "CC BY 3.0"

    q1 = build_stratified_candidate_queues(df, seed=20261231)
    q2 = build_stratified_candidate_queues(df, seed=20261231)
    assert q1 == q2
    assert list(q1.keys()) == ["Hip-Hop", "Rock"]


def test_audio_path_for_track_formats_fma_layout_and_rejects_out_of_range_ids(
    tmp_path: Path,
) -> None:
    resolved = audio_path_for_track(2, tmp_path)
    assert resolved == (tmp_path / "000" / "000002.mp3").resolve()
    with pytest.raises(ValueError):
        audio_path_for_track(-1, tmp_path)
    with pytest.raises(ValueError):
        audio_path_for_track(1_000_000, tmp_path)
