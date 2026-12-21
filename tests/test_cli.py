"""End-to-end CLI tests for pilot extraction, cache lifecycle, and retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from tarb.cli import main
from tarb.schema import FEATURE_NAMES


def _write_clip(path: Path, freq_hz: float, duration_s: float = 6.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 22050
    t = np.arange(int(round(duration_s * sr)), dtype=np.float32) / sr
    y = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    if path.suffix.lower() == ".mp3":
        sf.write(str(path), y, sr, format="MP3")
    else:
        sf.write(str(path), y, sr, subtype="FLOAT")


def test_cli_pilot_cold_warm_invalidation_and_query_end_to_end(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    # Build two genres with 3 tracks each; corrupt one candidate to test replacement.
    tracks_meta = [
        (1, "Electronic", 220.0, True),
        (2, "Electronic", 330.0, False),  # corrupt
        (3, "Electronic", 440.0, True),
        (4, "Rock", 550.0, True),
        (5, "Rock", 660.0, True),
        (6, "Rock", 770.0, True),
    ]
    rows = [
        ",set,set,track,track,track,track,track,artist,artist,album",
        ",subset,split,genre_top,title,duration,license,listens,id,name,title",
        "track_id,,,,,,,,,,",
    ]
    for tid, genre, freq, valid in tracks_meta:
        rows.append(
            f"{tid},small,training,{genre},Track {tid},30,CC BY 4.0,100,{tid},Artist {tid},Album {tid}"
        )
        tid_str = f"{tid:06d}"
        mp3_path = audio_dir / tid_str[:3] / f"{tid_str}.mp3"
        if valid:
            _write_clip(mp3_path, freq_hz=freq)
        else:
            mp3_path.parent.mkdir(parents=True, exist_ok=True)
            mp3_path.write_bytes(b"corrupted-not-audio")

    tracks_csv = tmp_path / "tracks.csv"
    tracks_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cache_db = tmp_path / "cache" / "songdna.sqlite"
    cold_dir = tmp_path / "cold"
    warm_dir = tmp_path / "warm"
    changed_dir = tmp_path / "changed"

    # 1. Cold run: selects 2 valid tracks per genre (4 total), using replacement if track 2 is sampled.
    rc = main(
        [
            "pilot",
            "--tracks-csv",
            str(tracks_csv),
            "--audio-dir",
            str(audio_dir),
            "--cache-db",
            str(cache_db),
            "--output-dir",
            str(cold_dir),
            "--seed",
            "42",
            "--per-genre",
            "2",
        ]
    )
    assert rc == 0
    cold_manifest = json.loads((cold_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert cold_manifest["accepted_count"] == 4
    assert cold_manifest["genre_counts"] == {"Electronic": 2, "Rock": 2}
    assert cold_manifest["cache_stats"]["reused_ok"] == 0
    assert cold_manifest["cache_stats"]["extracted_ok"] == 4
    assert all(rec["track_id"] != 2 for rec in cold_manifest["selected_tracks"])

    # 2. Warm run on the exact same 4 selected tracks: zero extractions, all 4 reused.
    rc = main(
        [
            "pilot",
            "--tracks-csv",
            str(tracks_csv),
            "--audio-dir",
            str(audio_dir),
            "--cache-db",
            str(cache_db),
            "--output-dir",
            str(warm_dir),
            "--manifest",
            str(cold_dir / "pilot_manifest.json"),
        ]
    )
    assert rc == 0
    warm_manifest = json.loads((warm_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert warm_manifest["cache_stats"]["reused_ok"] == 4
    assert warm_manifest["cache_stats"]["total_extractions"] == 0

    # 3. Isolated changed-setting run (--hop-length 1024): zero cache reuse.
    rc = main(
        [
            "pilot",
            "--tracks-csv",
            str(tracks_csv),
            "--audio-dir",
            str(audio_dir),
            "--cache-db",
            str(cache_db),
            "--output-dir",
            str(changed_dir),
            "--manifest",
            str(cold_dir / "pilot_manifest.json"),
            "--hop-length",
            "1024",
        ]
    )
    assert rc == 0
    changed_manifest = json.loads((changed_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert changed_manifest["settings_hash"] != cold_manifest["settings_hash"]
    assert changed_manifest["cache_stats"]["reused_ok"] == 0
    assert changed_manifest["cache_stats"]["extracted_ok"] == 4

    # 4. Query by catalog track ID and by unseen audio-only file.
    query_id = cold_manifest["selected_tracks"][0]["track_id"]
    query_out = tmp_path / "query_id.json"
    rc = main(
        [
            "query",
            "--preprocessed-csv",
            str(cold_dir / "pilot_preprocessed.csv"),
            "--manifest",
            str(cold_dir / "pilot_manifest.json"),
            "--track-id",
            str(query_id),
            "--k",
            "3",
            "--output-json",
            str(query_out),
        ]
    )
    assert rc == 0
    query_payload = json.loads(query_out.read_text(encoding="utf-8"))
    neighbor_ids = [n["track_id"] for n in query_payload["neighbors"]]
    assert len(neighbor_ids) == 3
    assert query_id not in neighbor_ids

    unseen_clip = tmp_path / "unseen.wav"
    _write_clip(unseen_clip, freq_hz=450.0)
    audio_query_out = tmp_path / "query_audio.json"
    rc = main(
        [
            "query",
            "--preprocessed-csv",
            str(cold_dir / "pilot_preprocessed.csv"),
            "--scaler-json",
            str(cold_dir / "pilot_scaler.json"),
            "--audio-file",
            str(unseen_clip),
            "--k",
            "3",
            "--output-json",
            str(audio_query_out),
        ]
    )
    assert rc == 0
    audio_query_payload = json.loads(audio_query_out.read_text(encoding="utf-8"))
    assert audio_query_payload["query"]["mode"] == "audio_only_file"
    assert len(audio_query_payload["neighbors"]) == 3

    # Verify CSV header order matches exact 54 feature names.
    header = (cold_dir / "pilot_features.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == ["track_id", "genre", "audio_sha256", "analyzed_duration_s", *FEATURE_NAMES]
