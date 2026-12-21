"""Focused tests for songdna_acoustic_v2 prompts, disk cache, concurrency lock, and retrieval isolation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import urllib.error
import urllib.request

import pandas as pd
import pytest

from tarb.dashboard import create_dashboard_server, load_dashboard_state
from tarb.lyrics import (
    ARABIC_LYRICS_GBNF,
    DecodingSettings,
    LyricsValidationError,
    OnDemandLyricsGenerator,
    PROMPT_VERSION,
    V2_PROMPT_VERSION,
    build_v2_acoustic_user_prompt,
    build_v2_system_prompt,
    build_v3_acoustic_user_prompt,
    build_v3_system_prompt,
    compute_lyrics_cache_key,
    extract_conditioning_values,
    validate_generated_lyrics,
)
from tarb.schema import FEATURE_NAMES
from tests.test_dashboard import _setup_dashboard_fixtures


_VALID_EN_8_LINES = "\n".join(
    [
        "Soft lights shimmer on the quiet street",
        "Footsteps echo to a gentle beat",
        "Shadows drift beneath the midnight sky",
        "Golden embers slowly floating by",
        "",
        "Hold the rhythm till the morning glow",
        "Waves of melody begin to flow",
        "Every heartbeat carries us along",
        "Rising brightly in a brand new song",
    ]
)

_VALID_AR_8_LINES = "\n".join(
    [
        "في سكون الليل يهمس القمر",
        "فوق موج البحر ينساب الوتر",
        "خطوات تمضي نحو فجر جديد",
        "تحمل الأحلام في لحن فريد",
        "",
        "نبض قلبي يلتقي مع النسيم",
        "في فضاء واسع حلو قديم",
        "تشرق الأنوار في كل الدروب",
        "تمنح الأرواح دفئاً للقلوب",
    ]
)


class _StubSubprocessGenerator(OnDemandLyricsGenerator):
    """Test subclass replacing only the external llama-cli subprocess boundary."""

    def __init__(self, *args, handler, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._handler = handler
        self.calls: list[tuple[str, str, int, str | None]] = []

    def _invoke_model(
        self,
        system_prompt: str,
        user_prompt: str,
        track_seed: int,
        grammar: str | None = None,
    ) -> str:
        self.calls.append((system_prompt, user_prompt, track_seed, grammar))
        return self._handler(system_prompt, user_prompt, track_seed)


def _dummy_model_and_cli(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "dummy.gguf"
    model_path.write_bytes(b"gguf-placeholder")
    model_path.with_suffix(".receipt.json").write_text(
        json.dumps(
            {
                "repository": "Qwen/Qwen2.5-3B-Instruct-GGUF",
                "revision": "7dabda4d13d513e3e842b20f0d435c732f172cbe",
                "filename": "dummy.gguf",
                "sha256": "abc123def456",
                "runtime": {"executable": "llama-cli.exe", "build": 11539},
            }
        ),
        encoding="utf-8",
    )
    cli_path = tmp_path / "llama-cli.exe"
    cli_path.write_bytes(b"exe-placeholder")
    return model_path, cli_path


def _post_json(url: str, payload: dict, content_type: str = "application/json") -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": content_type, "Content-Length": str(len(data))},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_v2_prompts_are_strictly_acoustic_and_symmetric_across_en_and_ar() -> None:
    row_data = {name: 0.42 for name in FEATURE_NAMES}
    row_data["tempo_bpm"] = 126.5
    row_data["rms_mean"] = 0.245
    row_data["rms_std"] = 0.088
    row_data["spectral_centroid_mean"] = 2345.0
    row_data["spectral_rolloff_mean"] = 5120.0
    row_data["zcr_mean"] = 0.0512
    # Metadata columns that must NEVER reach the model prompt.
    row_data["genre"] = "Electronic"
    row_data["title"] = "NeonMidnightSpecial"
    row_data["artist_name"] = "DJSecretArtist"
    row_data["listens"] = 987654

    conditioning = extract_conditioning_values(pd.Series(row_data))
    sys_en = build_v2_system_prompt("en")
    sys_ar = build_v2_system_prompt("ar")
    usr_en = build_v2_acoustic_user_prompt(conditioning, "en")
    usr_ar = build_v2_acoustic_user_prompt(conditioning, "ar")

    for text in (sys_en, sys_ar, usr_en, usr_ar):
        for forbidden in ("Electronic", "NeonMidnightSpecial", "DJSecretArtist", "987654"):
            assert forbidden not in text

    for usr in (usr_en, usr_ar):
        for expected in ("126.5 BPM", "0.245", "0.088", "2345 Hz", "5120 Hz", "0.0512"):
            assert expected in usr

    # Structure must be identical when swapping language word.
    assert sys_en.replace("English", "Arabic") == sys_ar
    assert usr_en.replace("English", "Arabic") == usr_ar


def test_lyrics_cache_key_determinism_and_instant_hit_on_repeat(tmp_path: Path) -> None:
    base_key = compute_lyrics_cache_key(
        track_id=10,
        language="en",
        model_sha256="sha_model_1",
        songdna_settings_hash="sha_dna_1",
        decoding_settings_hash="sha_dec_1",
        prompt_version=PROMPT_VERSION,
    )
    assert base_key == compute_lyrics_cache_key(
        track_id=10,
        language="en",
        model_sha256="sha_model_1",
        songdna_settings_hash="sha_dna_1",
        decoding_settings_hash="sha_dec_1",
        prompt_version=PROMPT_VERSION,
    )
    variants = [
        compute_lyrics_cache_key(11, "en", "sha_model_1", "sha_dna_1", "sha_dec_1", PROMPT_VERSION),
        compute_lyrics_cache_key(10, "ar", "sha_model_1", "sha_dna_1", "sha_dec_1", PROMPT_VERSION),
        compute_lyrics_cache_key(10, "en", "sha_model_2", "sha_dna_1", "sha_dec_1", PROMPT_VERSION),
        compute_lyrics_cache_key(10, "en", "sha_model_1", "sha_dna_2", "sha_dec_1", PROMPT_VERSION),
        compute_lyrics_cache_key(10, "en", "sha_model_1", "sha_dna_1", "sha_dec_2", PROMPT_VERSION),
        compute_lyrics_cache_key(10, "en", "sha_model_1", "sha_dna_1", "sha_dec_1", "v_other"),
    ]
    assert len(set(variants) | {base_key}) == 7

    model_path, cli_path = _dummy_model_and_cli(tmp_path)
    cache_dir = tmp_path / "lyrics_cache"
    gen = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=cache_dir,
        songdna_settings_hash="sha_dna_1",
        decoding=DecodingSettings(),
        handler=lambda _s, _u, _seed: _VALID_EN_8_LINES,
    )
    cond = {
        "tempo_bpm": 120.0,
        "rms_mean": 0.2,
        "rms_std": 0.05,
        "spectral_centroid_mean_hz": 2000.0,
        "spectral_rolloff_mean_hz": 4500.0,
        "zcr_mean": 0.04,
        "chroma_mean": 0.5,
        "spectral_contrast_mean_db": 20.0,
    }

    rec1, cached1 = gen.generate(10, cond, language="en")
    rec2, cached2 = gen.generate(10, cond, language="en")

    assert cached1 is False
    assert cached2 is True
    assert len(gen.calls) == 1
    assert rec1 == rec2
    for required_field in (
        "track_id",
        "language",
        "prompt_version",
        "model_path",
        "model_id",
        "model_sha256",
        "runtime",
        "decoding_settings",
        "conditioning",
        "system_prompt",
        "user_prompt",
        "lyrics_text",
        "validation_passed",
        "attempts_count",
        "attempt_seeds",
        "accepted_seed",
        "rejection_reasons",
        "latency_seconds",
        "generated_at_utc",
    ):
        assert required_field in rec1
    assert rec1["attempts_count"] == 1
    assert len(rec1["attempt_seeds"]) == 1
    assert rec1["rejection_reasons"] == []


def test_dashboard_single_flight_409_cached_bypass_lock_release_and_retrieval_invariance(
    tmp_path: Path,
) -> None:
    manifest_path, features_csv, scaler_json, audio_dir = _setup_dashboard_fixtures(tmp_path)
    model_path, cli_path = _dummy_model_and_cli(tmp_path)
    cache_dir = tmp_path / "lyrics_cache"

    entered = threading.Event()
    release = threading.Event()
    mode_flag = {"action": "ok"}

    def controlled_handler(_sys: str, _usr: str, _seed: int) -> str:
        if mode_flag["action"] == "block":
            entered.set()
            release.wait(timeout=5.0)
            return _VALID_EN_8_LINES
        if mode_flag["action"] == "timeout":
            raise subprocess.TimeoutExpired(cmd="llama-cli.exe", timeout=1.0)
        if mode_flag["action"] == "error":
            raise RuntimeError("simulated runtime failure")
        if mode_flag["action"] == "invalid":
            return "Chorus:\nToo short"
        return _VALID_AR_8_LINES if "العربية" in _sys else _VALID_EN_8_LINES

    gen = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=cache_dir,
        songdna_settings_hash="settings_hash_test",
        handler=controlled_handler,
    )
    state = load_dashboard_state(
        catalog_manifest_json=manifest_path,
        catalog_features_csv=features_csv,
        dev_scaler_json=scaler_json,
        audio_dir=audio_dir,
        fusion_weight=1.5,
        lyrics_generator=gen,
    )

    # Snapshot retrieval BEFORE any lyrics exist in cache.
    before_audio = state.query_neighbors(10, mode="audio", k=2)
    before_fused = state.query_neighbors(10, mode="fused", k=2)

    server = create_dashboard_server(state, host="127.0.0.1", port=0)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Pre-populate cache for track 30 (en).
        code, body = _post_json(f"{base}/api/generate_lyrics", {"track_id": 30, "lang": "en"})
        assert code == 200 and body["cached"] is False

        # 2. Start blocking generation on track 10 (en) in background thread.
        mode_flag["action"] = "block"
        t1_out: dict = {}

        def run_t1() -> None:
            t1_out["res"] = _post_json(f"{base}/api/generate_lyrics", {"track_id": 10, "lang": "en"})

        t1 = threading.Thread(target=run_t1)
        t1.start()
        assert entered.wait(timeout=5.0)

        # While track 10 is generating:
        # (a) /api/query and /api/audio remain responsive
        with urllib.request.urlopen(f"{base}/api/query?track_id=10&mode=audio&k=2", timeout=5) as r:
            assert r.status == 200
        with urllib.request.urlopen(f"{base}/api/audio/10", timeout=5) as r:
            assert r.status == 200

        # (b) Uncached track 20 gets HTTP 409 Conflict
        code_busy, body_busy = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "en"}
        )
        assert code_busy == 409
        assert "error" in body_busy

        # (c) Already-cached track 30 still returns 200 immediately without waiting on lock
        code_cached, body_cached = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 30, "lang": "en"}
        )
        assert code_cached == 200 and body_cached["cached"] is True

        release.set()
        t1.join(timeout=5.0)
        assert t1_out["res"][0] == 200

        # 3. Verify lock is cleanly released on timeout (504) and runtime error (500).
        mode_flag["action"] = "timeout"
        code_to, _ = _post_json(f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "en"})
        assert code_to == 504
        assert gen.is_busy is False

        mode_flag["action"] = "error"
        code_err, _ = _post_json(f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "en"})
        assert code_err == 500
        assert gen.is_busy is False

        mode_flag["action"] = "invalid"
        code_val, body_val = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "en"}
        )
        assert code_val == 422
        assert body_val["attempts"] == 3
        assert len(body_val["rejection_reasons"]) == 3
        assert gen.get_cached(20, "en") is None
        assert gen.is_busy is False

        # Subsequent request succeeds after error recovery.
        mode_flag["action"] = "ok"
        code_ok, body_ok = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 20, "lang": "ar"}
        )
        assert code_ok == 200 and body_ok["record"]["language"] == "ar"

        # 4. GET /api/lyrics checks cache without triggering generation.
        with urllib.request.urlopen(f"{base}/api/lyrics?track_id=20&lang=ar") as r:
            get_cached = json.loads(r.read().decode("utf-8"))
            assert get_cached["cached"] is True
        with urllib.request.urlopen(f"{base}/api/lyrics?track_id=20&lang=en") as r:
            get_miss = json.loads(r.read().decode("utf-8"))
            assert get_miss["cached"] is False

        # 5. Strict validation errors.
        c_ct, _ = _post_json(
            f"{base}/api/generate_lyrics", {"track_id": 10, "lang": "en"}, content_type="text/plain"
        )
        assert c_ct == 415
        c_lang, _ = _post_json(f"{base}/api/generate_lyrics", {"track_id": 10, "lang": "fr"})
        assert c_lang == 400
        c_bool, _ = _post_json(f"{base}/api/generate_lyrics", {"track_id": True, "lang": "en"})
        assert c_bool == 400
        c_404, _ = _post_json(f"{base}/api/generate_lyrics", {"track_id": 999999, "lang": "en"})
        assert c_404 == 404

        # 6. Verify bit-for-bit retrieval invariance AFTER disk cache is populated.
        after_audio = state.query_neighbors(10, mode="audio", k=2)
        after_fused = state.query_neighbors(10, mode="fused", k=2)
        assert before_audio == after_audio
        assert before_fused == after_fused
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2)


@pytest.mark.parametrize(
    ("language", "text", "expected_fragment"),
    [
        ("ar", _VALID_AR_8_LINES, None),
        ("en", _VALID_EN_8_LINES, None),
        ("ar", _VALID_AR_8_LINES.replace("القمر", "orrow"), "non_arabic_letters_detected"),
        ("ar", _VALID_AR_8_LINES.replace("الليل", "ال夜"), "non_arabic_letters_detected"),
        ("ar", "المقطع الأول:\n" + _VALID_AR_8_LINES, "section_label_detected"),
        ("ar", "\n".join(_VALID_AR_8_LINES.splitlines()[:6]), "line_count_out_of_range"),
        ("en", "Chorus:\n" + _VALID_EN_8_LINES, "section_label_detected"),
        ("en", "[Verse 1]\n" + _VALID_EN_8_LINES, "section_label_detected"),
        ("en", "\n".join(["Line"] * 13), "line_count_out_of_range"),
        ("en", "\n".join(["Line"] * 7), "line_count_out_of_range"),
    ],
)
def test_lyric_validator_accepts_clean_outputs_and_flags_script_label_and_length_violations(
    language: str, text: str, expected_fragment: str | None
) -> None:
    reasons = validate_generated_lyrics(text, language)
    if expected_fragment is None:
        assert reasons == []
    else:
        assert any(expected_fragment in reason for reason in reasons)


def test_v3_arabic_prompt_is_written_in_arabic_without_metadata_and_isolates_cache_from_v2() -> None:
    row_data = {name: 0.42 for name in FEATURE_NAMES}
    row_data["tempo_bpm"] = 126.5
    row_data["rms_mean"] = 0.245
    row_data["rms_std"] = 0.088
    row_data["spectral_centroid_mean"] = 2345.0
    row_data["spectral_rolloff_mean"] = 5120.0
    row_data["zcr_mean"] = 0.0512
    row_data["genre"] = "Electronic"
    row_data["title"] = "SecretTitle"
    row_data["artist_name"] = "SecretArtist"
    row_data["listens"] = 987654

    cond = extract_conditioning_values(pd.Series(row_data))
    sys_ar = build_v3_system_prompt("ar")
    usr_ar = build_v3_acoustic_user_prompt(cond, "ar")
    sys_en = build_v3_system_prompt("en")
    usr_en = build_v3_acoustic_user_prompt(cond, "en")

    for text in (sys_ar, usr_ar, sys_en, usr_en):
        for forbidden in ("Electronic", "SecretTitle", "SecretArtist", "987654"):
            assert forbidden not in text

    # Arabic v3 prompts contain zero Latin letters and include all 8 physical quantities.
    for ar_text in (sys_ar, usr_ar):
        assert not any(ch.isascii() and ch.isalpha() for ch in ar_text)
    for expected_num in ("126.5", "0.245", "0.088", "2345", "5120", "0.0512"):
        assert expected_num in usr_ar and expected_num in usr_en

    assert PROMPT_VERSION != V2_PROMPT_VERSION
    key_v2 = compute_lyrics_cache_key(10, "ar", "sha_m", "sha_d", "sha_dec", V2_PROMPT_VERSION)
    key_v3 = compute_lyrics_cache_key(
        10, "ar", "sha_m", "sha_d", "sha_dec", PROMPT_VERSION, grammar_used=True
    )
    assert key_v2 != key_v3


def test_generator_retries_with_new_seeds_records_rejections_and_fails_closed_after_3_attempts(
    tmp_path: Path,
) -> None:
    model_path, cli_path = _dummy_model_and_cli(tmp_path)
    cond = {
        "tempo_bpm": 100.0,
        "rms_mean": 0.2,
        "rms_std": 0.05,
        "spectral_centroid_mean_hz": 1800.0,
        "spectral_rolloff_mean_hz": 3600.0,
        "zcr_mean": 0.05,
        "chroma_mean": 0.4,
        "spectral_contrast_mean_db": 20.0,
    }

    # Case 1: Fails attempt 1 (Latin token in Arabic), passes attempt 2 -> cached with attempt metadata.
    outputs = [_VALID_AR_8_LINES.replace("القمر", "Morrow"), _VALID_AR_8_LINES]
    gen_retry = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=tmp_path / "cache_ok",
        songdna_settings_hash="sha_dna",
        handler=lambda _s, _u, _seed: outputs.pop(0),
    )
    record, cached = gen_retry.generate(68537, cond, language="ar")
    assert cached is False
    assert record["attempts_count"] == 2
    assert len(record["attempt_seeds"]) == 2
    assert record["attempt_seeds"][0] != record["attempt_seeds"][1]
    assert record["accepted_seed"] == record["attempt_seeds"][1]
    assert len(record["rejection_reasons"]) == 1
    assert record["grammar_used"] is True
    assert gen_retry.calls[0][3] == ARABIC_LYRICS_GBNF

    # Case 2: All 3 attempts fail -> raises LyricsValidationError and writes nothing to cache.
    gen_fail = _StubSubprocessGenerator(
        model_path=model_path,
        llama_cli_path=cli_path,
        cache_dir=tmp_path / "cache_fail",
        songdna_settings_hash="sha_dna",
        handler=lambda _s, _u, _seed: "Chorus:\nOnly two lines",
    )
    with pytest.raises(LyricsValidationError) as exc_info:
        gen_fail.generate(40243, cond, language="en")
    assert exc_info.value.attempts == 3
    assert len(set(exc_info.value.attempt_seeds)) == 3
    assert len(exc_info.value.rejection_reasons) == 3
    assert gen_fail.get_cached(40243, "en") is None
    assert gen_fail.calls[0][3] is None
