"""Focused behavioral tests for VAD-routed offline Whisper transcription and hybrid fallback."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import pytest

from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.lyrics import align_translated_synced_lines
from tarb.whisper_lyrics import (
    WhisperLyricsTranscriber,
    WhisperSegmentInfo,
    WhisperWordTiming,
    evaluate_vocal_segments,
    probe_matches_language,
)
from tests.test_dashboard import _make_wav_bytes, _setup_dashboard_fixtures
from tests.test_ondemand_lyrics import (
    _StubSubprocessGenerator,
    _VALID_AR_8_LINES,
    _VALID_EN_8_LINES,
    _dummy_model_and_cli,
    _post_json,
)


class _StubWhisperTranscriber(WhisperLyricsTranscriber):
    """Test subclass replacing only the CTranslate2 model boundary."""

    def __init__(
        self,
        model_dir: Path,
        cache_dir: Path,
        responses_by_stem: dict[str, tuple[list[WhisperSegmentInfo], str]],
    ) -> None:
        super().__init__(model_dir=model_dir, cache_dir=cache_dir)
        self._responses = responses_by_stem
        self.calls: list[str] = []

    def _run_whisper_on_file(self, audio_path: Path) -> tuple[list[WhisperSegmentInfo], str]:
        self.calls.append(audio_path.stem)
        return self._responses.get(audio_path.stem, ([], "en"))


def _dummy_whisper_dir(tmp_path: Path) -> Path:
    wdir = tmp_path / "whisper_small"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "model.bin").write_bytes(b"ct2-placeholder")
    (wdir / "config.json").write_text("{}", encoding="utf-8")
    return wdir


@pytest.mark.parametrize(
    ("segments", "lang", "expected_has_vocals", "expected_reason"),
    [
        (
            [
                WhisperSegmentInfo(0.0, 4.0, "  ♪ City lights shine across the river ♪ ", 0.20, -0.35),
                WhisperSegmentInfo(4.2, 8.5, "We keep walking through the night", 0.82, -0.45),
            ],
            "en",
            True,
            "ok",
        ),
        (
            [
                WhisperSegmentInfo(0.5, 5.0, "يا ليل الصب متى غده أقيام الساعة موعده", 0.30, -0.40),
            ],
            "ar",
            True,
            "ok",
        ),
        (
            [],
            "en",
            False,
            "no_vad_vocals",
        ),
        (
            [
                WhisperSegmentInfo(0.0, 4.0, "[Music] Thank you for watching!", 0.15, -0.30),
            ],
            "en",
            False,
            "no_vad_vocals",
        ),
        (
            [
                WhisperSegmentInfo(0.0, 5.0, "Yeah yeah yeah yeah yeah yeah yeah", 0.25, -0.40),
            ],
            "en",
            False,
            "insufficient_vocal_speech",
        ),
        (
            [
                WhisperSegmentInfo(0.0, 6.0, "I should be just jumpin'", 0.54, -0.91),
            ],
            "en",
            True,
            "ok",
        ),
        (
            [
                WhisperSegmentInfo(0.0, 4.5, "Garbled low confidence noise words here today", 0.84, -1.35),
            ],
            "en",
            False,
            "no_vad_vocals",
        ),
    ],
)
def test_vocal_segment_filter_accepts_sung_verses_and_rejects_hallucinations_or_instrumentals(
    segments: list[WhisperSegmentInfo],
    lang: str,
    expected_has_vocals: bool,
    expected_reason: str,
) -> None:
    outcome = evaluate_vocal_segments(segments, detected_language=lang)
    assert outcome.has_vocals is expected_has_vocals
    assert outcome.reason == expected_reason
    if expected_has_vocals:
        assert "♪" not in outcome.lyrics_text


def test_probe_matches_language_rejects_corrupted_mixed_script_noise() -> None:
    corrupted = {"has_vocals": True, "lyrics_text": "ʻἀἀἀἀἀἀἀἀἀἀἀἀἀ and your child"}
    clean_en = {"has_vocals": True, "lyrics_text": "She loves you, she loves you, she loves you"}
    assert probe_matches_language(corrupted, "en") is False
    assert probe_matches_language(clean_en, "en") is True


def test_evaluate_vocal_segments_preserves_word_timestamps_for_live_sync() -> None:
    seg = WhisperSegmentInfo(
        start_s=1.2,
        end_s=4.5,
        text="City lights shine bright tonight",
        no_speech_prob=0.18,
        avg_logprob=-0.35,
        words=(
            WhisperWordTiming(1.2, 1.8, " City"),
            WhisperWordTiming(1.8, 2.4, " lights"),
            WhisperWordTiming(2.4, 3.1, " shine"),
            WhisperWordTiming(3.1, 3.8, " bright"),
            WhisperWordTiming(3.8, 4.5, " tonight"),
        ),
    )
    outcome = evaluate_vocal_segments([seg], detected_language="en")
    assert outcome.has_vocals is True
    assert len(outcome.synced_lines) == 1
    line0 = outcome.synced_lines[0]
    assert line0["start_s"] == 1.2
    assert line0["end_s"] == 4.5
    assert [w["w"] for w in line0["words"]] == ["City", "lights", "shine", "bright", "tonight"]
    assert line0["words"][0]["s"] == 1.2
    assert line0["words"][-1]["e"] == 4.5


def test_dashboard_hybrid_lyrics_routes_vocals_to_transcribed_and_instrumentals_to_synthesized(
    tmp_path: Path,
) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    model_path, cli_path = _dummy_model_and_cli(tmp_path)
    whisper_dir = _dummy_whisper_dir(tmp_path)
    cache_dir = tmp_path / "lyrics_cache"

    def _stub_llm(sys_p: str, usr_p: str, _seed: int) -> str:
        if "ترجم" in usr_p:
            return "1. نمشي في الشارع الليلة\n2. كل إيقاع يلمع بشدة"
        if "Translate" in usr_p:
            return "1. Walking down the street tonight\n2. Every rhythm shining bright"
        return _VALID_AR_8_LINES if "العربية" in sys_p else _VALID_EN_8_LINES

    synth_gen = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=cache_dir,
        songdna_settings_hash="sha_dna",
        handler=_stub_llm,
    )
    whisper_stub = _StubWhisperTranscriber(
        model_dir=whisper_dir,
        cache_dir=cache_dir,
        responses_by_stem={
            "000010": (
                [
                    WhisperSegmentInfo(0.0, 4.0, "Walking down the avenue tonight", 0.25, -0.35),
                    WhisperSegmentInfo(4.0, 8.0, "Every rhythm burning bright", 0.30, -0.38),
                ],
                "en",
            ),
            "000020": ([], "en"),
            "clip": (
                [
                    WhisperSegmentInfo(0.0, 3.8, "Uploaded vocals singing loud and clear", 0.15, -0.30),
                ],
                "en",
            ),
        },
    )

    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        lyrics_generator=synth_gen,
        whisper_transcriber=whisper_stub,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. Vocal track (ID 10, EN) -> Transcribed via Whisper, cached on second call.
        code_v1, body_v1 = _post_json(f"{base}/api/generate_lyrics", {"track_id": 10, "lang": "en"})
        assert code_v1 == 200
        assert body_v1["record"]["mode"] == "transcribed"
        assert "avenue tonight" in body_v1["record"]["lyrics_text"]
        assert len(synth_gen.calls) == 0

        # GET /api/lyrics now returns the cached transcribed record immediately.
        with urllib.request.urlopen(f"{base}/api/lyrics?track_id=10&lang=en", timeout=5) as resp:
            cached_get = json.loads(resp.read().decode("utf-8"))
        assert cached_get["cached"] is True
        assert cached_get["record"]["mode"] == "transcribed"

        # 2. Requesting AR on an English vocal track translates the real lyrics with preserved timestamps.
        code_ar, body_ar = _post_json(f"{base}/api/generate_lyrics", {"track_id": 10, "lang": "ar"})
        assert code_ar == 200
        assert body_ar["record"]["mode"] == "translated"
        assert body_ar["record"]["language"] == "ar"
        assert len(body_ar["record"]["synced_lines"]) == 2
        assert body_ar["record"]["synced_lines"][0]["start_s"] == 0.0
        assert body_ar["record"]["synced_lines"][0]["end_s"] == 4.0
        assert body_ar["record"]["synced_lines"][1]["start_s"] == 4.0
        assert body_ar["record"]["synced_lines"][1]["end_s"] == 8.0
        assert "نمشي في الشارع" in body_ar["record"]["lyrics_text"]
        assert len(synth_gen.calls) == 1

        # GET /api/lyrics now returns the cached translated record immediately.
        with urllib.request.urlopen(f"{base}/api/lyrics?track_id=10&lang=ar", timeout=5) as resp:
            cached_tr = json.loads(resp.read().decode("utf-8"))
        assert cached_tr["cached"] is True
        assert cached_tr["record"]["mode"] == "translated"

        # 3. Instrumental track (ID 20, EN) -> No vocals detected -> automatic synthesized fallback.
        code_inst, body_inst = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "en"}
        )
        assert code_inst == 200
        assert body_inst["record"]["mode"] == "synthesized"
        assert len(synth_gen.calls) == 2

        # 4. Uploaded 30s WAV clip -> Transcribed in-memory with zero disk files written for upload.
        disk_files_before = sorted(p.name for p in cache_dir.glob("*.json"))
        wav_bytes = _make_wav_bytes(6.0, freq_hz=440.0)
        up_req = urllib.request.Request(
            f"{base}/api/analyze?mode=audio&k=2",
            data=wav_bytes,
            method="POST",
            headers={
                "Content-Type": "audio/wav",
                "Content-Length": str(len(wav_bytes)),
                "X-Filename": "vocal_demo.wav",
            },
        )
        with urllib.request.urlopen(up_req, timeout=10) as resp:
            up_payload = json.loads(resp.read().decode("utf-8"))
        clip_sha = up_payload["clip"]["sha256"]

        code_up, body_up = _post_json(
            f"{base}/api/generate_lyrics", {"sha256": clip_sha, "lang": "en"}
        )
        assert code_up == 200
        assert body_up["record"]["mode"] == "transcribed"
        assert "Uploaded vocals" in body_up["record"]["lyrics_text"]
        disk_files_after = sorted(p.name for p in cache_dir.glob("*.json"))
        assert disk_files_after == disk_files_before

        # 5. HTML exposes lyrics deck without the removed Transcribed/LIVE badge and without breaking CSP.
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="lyrics-studio"' in html
        assert 'id="lyrics-mode-badge"' not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_full_catalog_background_prewarm_caches_all_tracks_permanently(tmp_path: Path) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    model_path, cli_path = _dummy_model_and_cli(tmp_path)
    whisper_dir = _dummy_whisper_dir(tmp_path)
    cache_dir = tmp_path / "lyrics_cache"

    synth_gen = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=cache_dir,
        songdna_settings_hash="sha_dna",
        handler=lambda _sys, _usr, _seed: _VALID_EN_8_LINES,
    )
    whisper_stub = _StubWhisperTranscriber(
        model_dir=whisper_dir,
        cache_dir=cache_dir,
        responses_by_stem={
            "000010": ([WhisperSegmentInfo(0.0, 4.5, "Singing through the evening rain tonight", 0.2, -0.3)], "en"),
            "000020": ([], "en"),
            "000030": ([WhisperSegmentInfo(0.0, 4.5, "Drums rolling loud across the canyon", 0.2, -0.3)], "en"),
        },
    )
    whisper_stub.allow_prefetch = True

    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        lyrics_generator=synth_gen,
        whisper_transcriber=whisper_stub,
    )
    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    try:
        import time

        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if (
                whisper_stub.get_cached_for_language(10, "en") is not None
                and synth_gen.get_cached(20, "en") is not None
                and whisper_stub.get_cached_for_language(30, "en") is not None
            ):
                break
            time.sleep(0.1)

        assert whisper_stub.get_cached_for_language(10, "en") is not None
        assert synth_gen.get_cached(20, "en") is not None
        assert whisper_stub.get_cached_for_language(30, "en") is not None

        # Revisiting already-cached tracks never invokes Whisper again
        calls_before = len(whisper_stub.calls)
        _, was_cached = whisper_stub.probe_catalog_track(10, audio_dir / "000" / "000010.mp3")
        assert was_cached is True
        assert len(whisper_stub.calls) == calls_before
    finally:
        server.server_close()


def test_align_translated_synced_lines_preserves_exact_and_proportional_timestamps() -> None:
    src = [
        {"start_s": 1.0, "end_s": 4.2, "text": "Walking down the road"},
        {"start_s": 4.5, "end_s": 9.0, "text": "Under neon lights"},
    ]
    exact = align_translated_synced_lines("1. أسير في الطريق\n2. تحت أضواء النيون", src)
    assert len(exact) == 2
    assert exact[0]["start_s"] == 1.0 and exact[0]["end_s"] == 4.2
    assert exact[1]["text"] == "تحت أضواء النيون"

    merged = align_translated_synced_lines("1. أسير تحت أضواء النيون", src)
    assert len(merged) == 1
    assert merged[0]["start_s"] == 1.0 and merged[0]["end_s"] == 9.0
