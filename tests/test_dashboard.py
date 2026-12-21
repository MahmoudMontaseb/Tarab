"""Focused tests for the offline localhost dashboard server and security boundaries."""

from __future__ import annotations

import http.client
import io
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import tarb.dashboard as dashboard_mod
from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.retrieval import AudioPreprocessor, EnhancedAudioRetriever
from tarb.schema import FEATURE_NAMES


def _make_wav_bytes(duration_s: float, freq_hz: float = 330.0, amplitude: float = 0.25, sr: int = 22050) -> bytes:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    if amplitude > 0.0:
        signal = (
            amplitude * np.sin(2.0 * np.pi * freq_hz * t)
            + (amplitude * 0.4) * np.sin(2.0 * np.pi * (freq_hz * 1.5) * t)
        ).astype(np.float32)
    else:
        signal = np.zeros(n, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()


def _setup_dashboard_fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    audio_dir = tmp_path / "audio"
    rng = np.random.default_rng(11)
    manifest_tracks = []
    feature_rows = []
    for tid, genre, artist_id in [(10, "Electronic", 1), (20, "Electronic", 2), (30, "Rock", 3)]:
        tid_str = f"{tid:06d}"
        mp3 = audio_dir / tid_str[:3] / f"{tid_str}.mp3"
        mp3.parent.mkdir(parents=True, exist_ok=True)
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / sr
        sf.write(
            str(mp3),
            (0.2 * np.sin(2.0 * np.pi * (200 + tid * 5) * t)).astype(np.float32),
            sr,
            format="MP3",
        )

        vec = rng.normal(loc=0.5, scale=0.2, size=54)
        manifest_tracks.append(
            {
                "track_id": tid,
                "genre": genre,
                "title": f"Track {tid}",
                "artist_id": artist_id,
                "artist_name": f"Artist {artist_id}",
                "album_title": "Album",
                "license": "CC BY 4.0",
                "split": "training",
                "audio_relpath": f"{tid_str[:3]}/{tid_str}.mp3",
                "audio_sha256": f"sha_{tid}",
                "analyzed_duration_s": 1.0,
                "source_sample_rate": sr,
            }
        )
        row = {
            "track_id": tid,
            "genre": genre,
            "artist_id": artist_id,
            "split": "training",
            "audio_sha256": f"sha_{tid}",
            "analyzed_duration_s": 1.0,
        }
        for name, val in zip(FEATURE_NAMES, vec, strict=True):
            row[name] = float(val)
        feature_rows.append(row)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"selected_tracks": manifest_tracks}), encoding="utf-8")

    features_df = pd.DataFrame(feature_rows)
    features_csv = tmp_path / "features.csv"
    features_df.to_csv(features_csv, index=False)

    scaler = AudioPreprocessor(feature_names=FEATURE_NAMES)
    scaler.fit(features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    scaler_json = tmp_path / "scaler.json"
    scaler.save(scaler_json)

    return manifest_path, features_csv, scaler_json, audio_dir


def _setup_dashboard_v2_fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    audio_dir = tmp_path / "audio"
    rng = np.random.default_rng(11)
    manifest_tracks = []
    feature_rows = []
    specs = [
        (10, "Electronic", 1),
        (11, "Electronic", 2),
        (12, "Electronic", 3),
        (20, "Folk", 4),
        (21, "Folk", 5),
        (22, "Folk", 6),
        (30, "Rock", 7),
        (31, "Rock", 8),
        (32, "Rock", 9),
    ]
    for idx, (tid, genre, artist_id) in enumerate(specs):
        tid_str = f"{tid:06d}"
        mp3 = audio_dir / tid_str[:3] / f"{tid_str}.mp3"
        mp3.parent.mkdir(parents=True, exist_ok=True)
        sr = 22050
        dur = 6.0 if idx == 0 else 1.0
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        sf.write(
            str(mp3),
            (0.2 * np.sin(2.0 * np.pi * (200 + tid * 5) * t)).astype(np.float32),
            sr,
            format="MP3",
        )

        shift = {"Electronic": -0.6, "Folk": 0.0, "Rock": 0.7}[genre]
        vec = rng.normal(loc=0.5 + shift, scale=0.2, size=54)
        manifest_tracks.append(
            {
                "track_id": tid,
                "genre": genre,
                "title": f"Track {tid}",
                "artist_id": artist_id,
                "artist_name": f"Artist {artist_id}",
                "album_title": "Album",
                "license": "CC BY 4.0",
                "split": "training",
                "audio_relpath": f"{tid_str[:3]}/{tid_str}.mp3",
                "audio_sha256": f"sha_{tid}",
                "analyzed_duration_s": dur,
                "source_sample_rate": sr,
            }
        )
        row = {
            "track_id": tid,
            "genre": genre,
            "artist_id": artist_id,
            "split": "training",
            "audio_sha256": f"sha_{tid}",
            "analyzed_duration_s": dur,
        }
        for name, val in zip(FEATURE_NAMES, vec, strict=True):
            row[name] = float(val)
        feature_rows.append(row)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"selected_tracks": manifest_tracks}), encoding="utf-8")

    features_df = pd.DataFrame(feature_rows)
    features_csv = tmp_path / "features.csv"
    features_df.to_csv(features_csv, index=False)

    X_raw = features_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    scaler = AudioPreprocessor(feature_names=FEATURE_NAMES)
    scaler.fit(X_raw)
    scaler_json = tmp_path / "scaler.json"
    scaler.save(scaler_json)

    v2_dir = tmp_path / "v2_model"
    retriever = EnhancedAudioRetriever(svm_c=1.0, alpha=1.0, random_state=42)
    retriever.fit(X_raw, features_df["genre"].astype(str).tolist())
    retriever.save(v2_dir)

    return manifest_path, features_csv, scaler_json, audio_dir, v2_dir


def test_dashboard_rejects_non_loopback_host_and_serves_local_endpoints_safely(
    tmp_path: Path,
) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        fusion_weight=1.5,
    )

    with pytest.raises(ValueError, match="127.0.0.1"):
        create_dashboard_server(state, host="0.0.0.0", port=0)

    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "http://" not in html and "https://" not in html  # zero external CDN assets
            csp = resp.headers.get("Content-Security-Policy", "")
            assert "default-src 'self'" in csp
            assert "media-src 'self' blob:" in csp
            assert "font-src 'self'" in csp
            assert "img-src 'self' data:" in csp
            assert resp.headers.get("X-Frame-Options") == "DENY"

        with urllib.request.urlopen(f"{base}/api/query?track_id=10&mode=audio&k=2") as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["query"]["track_id"] == 10
            assert len(payload["query"]["radar"]) == 7
            neighbor_ids = [n["track_id"] for n in payload["neighbors"]]
            assert 10 not in neighbor_ids
            assert len(neighbor_ids) == 2
            assert all("genre_blend" in n for n in payload["neighbors"])

        # Verify HEAD and HTTP Range (prefix, suffix, and 416 invalid) on audio streaming.
        head_req = urllib.request.Request(f"{base}/api/audio/10", method="HEAD")
        with urllib.request.urlopen(head_req) as resp:
            assert resp.status == 200
            assert resp.headers.get("Accept-Ranges") == "bytes"
            total_size = int(resp.headers["Content-Length"])
            assert total_size > 64

        req = urllib.request.Request(f"{base}/api/audio/10", headers={"Range": "bytes=0-63"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 206
            assert len(resp.read()) == 64

        suffix_req = urllib.request.Request(f"{base}/api/audio/10", headers={"Range": "bytes=-32"})
        with urllib.request.urlopen(suffix_req) as resp:
            assert resp.status == 206
            assert resp.headers["Content-Range"] == f"bytes {total_size - 32}-{total_size - 1}/{total_size}"
            assert len(resp.read()) == 32

        with pytest.raises(urllib.error.HTTPError) as exc_range:
            urllib.request.urlopen(
                urllib.request.Request(f"{base}/api/audio/10", headers={"Range": "bytes=-"})
            )
        assert exc_range.value.code == 416
        assert exc_range.value.headers.get("Content-Range") == f"bytes */{total_size}"

        # Verify path traversal, malformed limit, and Unicode superscript digits return 400.
        for bad_url in (
            f"{base}/api/audio/..%2Fsecret",
            f"{base}/api/audio/%C2%B2",
            f"{base}/api/catalog?limit=abc",
            f"{base}/api/query?track_id=%C2%B2",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_url)
            assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_analyze_endpoint_happy_path_and_error_gates(tmp_path: Path) -> None:
    manifest_path, features_csv, scaler_json, audio_dir, v2_dir = _setup_dashboard_v2_fixtures(
        tmp_path
    )
    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        fusion_weight=1.0,
        v2_model_dir=v2_dir,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /api/query?include=dna returns blend, segments, source_duration_s, and neighbor blends.
        with urllib.request.urlopen(f"{base}/api/query?track_id=10&mode=audio&k=3&include=dna") as resp:
            q_payload = json.loads(resp.read().decode("utf-8"))
            assert q_payload["v2_model_ready"] is True
            assert len(q_payload["query"]["genre_blend"]) == 3
            assert len(q_payload["query"]["segments"]) >= 1
            assert q_payload["query"]["source_duration_s"] >= 5.0
            assert len(q_payload["neighbors"]) == 3
            assert all(len(n["genre_blend"]) == 2 for n in q_payload["neighbors"])

        # 2. POST /api/analyze happy path (6s WAV) + LRU cache re-query with cold_start mode.
        wav_ok = _make_wav_bytes(6.0, freq_hz=440.0, amplitude=0.25)
        req_ok = urllib.request.Request(
            f"{base}/api/analyze?mode=audio&k=4",
            data=wav_ok,
            method="POST",
            headers={"Content-Type": "audio/wav", "X-Filename": "demo_clip.wav"},
        )
        with urllib.request.urlopen(req_ok) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["mode"] == "audio"
            assert data["clip"]["filename"] == "demo_clip.wav"
            assert data["clip"]["analyzed_duration_s"] >= 5.0
            assert data["clip"]["source_duration_s"] >= 5.0
            assert len(data["radar"]) == 7
            assert len(data["genre_blend"]) == 3
            assert abs(sum(g["p"] for g in data["genre_blend"]) - 1.0) < 1e-4
            assert len(data["segments"]) >= 1
            assert len(data["neighbors"]) == 4
            assert all(len(n["genre_blend"]) == 2 for n in data["neighbors"])
            clip_sha = data["clip"]["sha256"]

        with urllib.request.urlopen(
            f"{base}/api/analyze?sha256={clip_sha}&mode=cold_start&k=3&filename=demo_clip.wav"
        ) as resp:
            cached_data = json.loads(resp.read().decode("utf-8"))
            assert cached_data["mode"] == "cold_start"
            assert len(cached_data["neighbors"]) == 3

        # 3. 415 Unsupported Media Type (bad MIME & bad X-Filename extension).
        for mime, fname in (("text/plain", "note.txt"), ("audio/wav", "malware.exe")):
            req_415 = urllib.request.Request(
                f"{base}/api/analyze",
                data=b"abc",
                method="POST",
                headers={"Content-Type": mime, "X-Filename": fname},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_415:
                urllib.request.urlopen(req_415)
            assert exc_415.value.code == 415
            err_body = json.loads(exc_415.value.read().decode("utf-8"))
            assert err_body["error"] == "unsupported_type"

        # 4. 413 Payload Too Large (> 15 MB) via Content-Length header check.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/api/analyze")
            conn.putheader("Content-Type", "audio/wav")
            conn.putheader("X-Filename", "huge.wav")
            conn.putheader("Content-Length", str(15 * 1024 * 1024 + 1))
            conn.endheaders()
            resp_413 = conn.getresponse()
            assert resp_413.status == 413
            err_413 = json.loads(resp_413.read().decode("utf-8"))
            assert err_413["error"] == "file_too_large"
        finally:
            conn.close()

        # 5. 400 Too short (< 5s).
        wav_short = _make_wav_bytes(2.0, freq_hz=440.0, amplitude=0.25)
        req_short = urllib.request.Request(
            f"{base}/api/analyze",
            data=wav_short,
            method="POST",
            headers={"Content-Type": "audio/wav", "X-Filename": "short.wav"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_short:
            urllib.request.urlopen(req_short)
        assert exc_short.value.code == 400
        err_short = json.loads(exc_short.value.read().decode("utf-8"))
        assert err_short["error"] == "audio_too_short"
        assert err_short["detail"]["analyzed_duration_s"] < 5.0

        # 6. 422 Silent clip.
        wav_silent = _make_wav_bytes(6.0, amplitude=0.0)
        req_silent = urllib.request.Request(
            f"{base}/api/analyze",
            data=wav_silent,
            method="POST",
            headers={"Content-Type": "audio/wav", "X-Filename": "silent.wav"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_silent:
            urllib.request.urlopen(req_silent)
        assert exc_silent.value.code == 422
        err_silent = json.loads(exc_silent.value.read().decode("utf-8"))
        assert err_silent["error"] == "audio_silent"

        # 7. 422 Decode failure.
        req_corrupt = urllib.request.Request(
            f"{base}/api/analyze",
            data=b"not a valid audio file at all",
            method="POST",
            headers={"Content-Type": "audio/mpeg", "X-Filename": "corrupt.mp3"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_corrupt:
            urllib.request.urlopen(req_corrupt)
        assert exc_corrupt.value.code == 422
        err_corrupt = json.loads(exc_corrupt.value.read().decode("utf-8"))
        assert err_corrupt["error"] == "decode_failed"

        # 8. 409 Server busy when analyze_lock is held.
        wav_other = _make_wav_bytes(6.0, freq_hz=520.0, amplitude=0.25)
        state.analyze_lock.acquire()
        try:
            req_busy = urllib.request.Request(
                f"{base}/api/analyze",
                data=wav_other,
                method="POST",
                headers={"Content-Type": "audio/wav", "X-Filename": "busy.wav"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc_busy:
                urllib.request.urlopen(req_busy)
            assert exc_busy.value.code == 409
            err_busy = json.loads(exc_busy.value.read().decode("utf-8"))
            assert err_busy["error"] == "server_busy"
        finally:
            state.analyze_lock.release()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_confined_static_routes_and_csp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    fake_static = tmp_path / "static"
    (fake_static / "js").mkdir(parents=True)
    (fake_static / "vendor").mkdir(parents=True)
    (fake_static / "fonts").mkdir(parents=True)
    (fake_static / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    (fake_static / "style.css").write_text("body{color:#F4F4F5;}", encoding="utf-8")
    (fake_static / "icons.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    (fake_static / "tarb_logo.ico").write_bytes(b"\x00\x00\x01\x00dummyico")
    (fake_static / "js" / "main.js").write_text("export const ok = 1;", encoding="utf-8")
    (fake_static / "vendor" / "gsap.min.js").write_text("window.gsap={};", encoding="utf-8")
    (fake_static / "fonts" / "Satoshi-500.woff2").write_bytes(b"wOF2dummy")
    (tmp_path / "secret.js").write_text("secret", encoding="utf-8")

    monkeypatch.setattr(dashboard_mod, "STATIC_DIR", fake_static)

    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        expected_assets = [
            ("/icons.svg", "image/svg+xml"),
            ("/favicon.ico", "image/x-icon"),
            ("/tarb_logo.ico", "image/x-icon"),
            ("/js/main.js", "application/javascript"),
            ("/vendor/gsap.min.js", "application/javascript"),
            ("/fonts/Satoshi-500.woff2", "font/woff2"),
        ]
        for route, expected_ct in expected_assets:
            with urllib.request.urlopen(f"{base}{route}") as resp:
                assert resp.status == 200
                assert expected_ct in resp.headers.get("Content-Type", "")
                csp = resp.headers.get("Content-Security-Policy", "")
                assert "media-src 'self' blob:" in csp

            head_req = urllib.request.Request(f"{base}{route}", method="HEAD")
            with urllib.request.urlopen(head_req) as resp:
                assert resp.status == 200

        # Traversal and non-allowlisted extensions must be rejected with 404.
        for bad_route in (
            "/js/..%2F..%2Fsecret.js",
            "/js/../../secret.js",
            "/fonts/notfont.ttf",
            "/vendor/evil.py",
            "/secret.js",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                urllib.request.urlopen(f"{base}{bad_route}")
            assert exc_bad.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
