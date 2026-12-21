"""Focused tests for SongDNA lyric conditioning prompts and drelhaj/Tarab evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from tarb.lyrics import (
    build_conditioned_user_prompt,
    build_unconditioned_user_prompt,
    extract_conditioning_values,
    parse_llama_cli_output,
)
from tarb.schema import FEATURE_NAMES
from tarb.tarab_eval import (
    build_frozen_tarab_reference_sample,
    compute_song_structure_metrics,
    evaluate_lyrics_against_tarab,
    normalize_arabic_line,
)


def test_arabic_normalization_and_song_structure_metrics() -> None:
    raw = "أَحبُّ اللّيْلَ وَالقَمَرَ 123!\nأحب الليل والقمر\nسافرنا إلى البحر"
    assert normalize_arabic_line("أَحبُّ اللّيْلَ وَالقَمَرَ 123!") == "احب الليل والقمر"

    metrics = compute_song_structure_metrics(raw)
    assert metrics["line_count"] == 3
    # First two lines normalize identically -> 2 unique of 3 -> repetition = 1/3.
    assert abs(metrics["line_repetition_rate"] - (1.0 / 3.0)) < 1e-9
    assert metrics["mean_words_per_line"] == 3.0


def test_tarab_reconstruction_deduplication_and_phrase_overlap_flagging(tmp_path: Path) -> None:
    tarab_csv = tmp_path / "tarab.csv"
    pd.DataFrame(
        [
            {"art_id": 10, "verse_order": 2, "verse_lyrics": "والشمس تشرق فوق الجبل العالي", "type": "song", "dialect": "MSA", "corpus_version": "Habibi"},
            {"art_id": 10, "verse_order": 1, "verse_lyrics": "في ليل هادئ جميل نغني معا", "type": "song", "dialect": "MSA", "corpus_version": "Habibi"},
            # Exact duplicate work under a different art_id -> must be removed.
            {"art_id": 11, "verse_order": 1, "verse_lyrics": "في ليل هادئ جميل نغني معاً", "type": "song", "dialect": "MSA", "corpus_version": "Habibi"},
            {"art_id": 11, "verse_order": 2, "verse_lyrics": "والشمس تشرق فوق الجبل العالي", "type": "song", "dialect": "MSA", "corpus_version": "Habibi"},
            # Non-song row -> must be filtered out.
            {"art_id": 12, "verse_order": 1, "verse_lyrics": "قصيدة شعرية غير غنائية هنا", "type": "poem", "dialect": "Classical", "corpus_version": "Poem"},
            # Second unique song.
            {"art_id": 15, "verse_order": 1, "verse_lyrics": "يا بحر احكي لنا عن السفر", "type": "song", "dialect": "Egyptian", "corpus_version": "Tarab"},
        ]
    ).to_csv(tarab_csv, index=False)

    ref_json = tmp_path / "frozen_ref.json"
    sample = build_frozen_tarab_reference_sample(tarab_csv, ref_json, sample_size=10, seed=42)
    den = sample["denominators"]
    assert den["reconstructed_songs_by_art_id"] == 3
    assert den["duplicate_works_removed"] == 1
    assert den["unique_deduplicated_songs"] == 2
    assert den["frozen_reference_sample_size"] == 2
    # Confirm verse_order sorting put verse 1 before verse 2 for art_id 10.
    art10 = next(s for s in sample["sample_songs"] if s["art_id"] == 10)
    assert art10["normalized_text"].splitlines()[0].startswith("في ليل")

    gen_json = tmp_path / "gen.json"
    gen_json.write_text(
        json.dumps(
            {
                "generations": [
                    {
                        "track_id": 101,
                        "mode": "conditioned",
                        # Contains a 6-word normalized phrase match from art_id 10.
                        "lyrics_text": "في ليل هادئ جميل نغني معا\nسطر اصلي جديد تماما هنا",
                    },
                    {
                        "track_id": 101,
                        "mode": "unconditioned",
                        "lyrics_text": "نجوم السماء تضيء درب المسافرين\nانغام هادئة تملأ المكان فرحا",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "tarab_eval.json"
    report = evaluate_lyrics_against_tarab(gen_json, ref_json, out_json, min_phrase_words=5)
    flags = report["long_phrase_overlap_flags"]
    assert flags["flagged_matches_count"] == 1
    assert flags["flags"][0]["reference_art_id"] == 10
    assert flags["flags"][0]["word_length"] == 6


def test_non_contiguous_reference_ngrams_are_not_falsely_merged_into_one_phrase() -> None:
    from tarb.tarab_eval import _build_reference_ngram_positions, find_long_phrase_matches

    ref_songs = [
        {
            "art_id": 99,
            "normalized_text": "الف باء تاء ثاء جيم سطر فاصل بعيد حاء خاء دال ذال راء",
        }
    ]
    pos_index = _build_reference_ngram_positions(ref_songs, min_phrase_words=5)
    # Generated places the two separated 5-grams directly adjacent -> must flag TWO 5-word matches, NOT one 10-word match!
    gen_text = "الف باء تاء ثاء جيم حاء خاء دال ذال راء"
    matches = find_long_phrase_matches(gen_text, pos_index, min_phrase_words=5)
    assert len(matches) == 2
    assert all(m["word_length"] == 5 for m in matches)


def test_conditioning_prompts_contain_measured_values_and_no_corpus_text() -> None:
    row_data = {name: 0.5 for name in FEATURE_NAMES}
    row_data["tempo_bpm"] = 128.4
    row_data["spectral_centroid_mean"] = 2450.0
    cond = extract_conditioning_values(pd.Series(row_data))
    cond_prompt = build_conditioned_user_prompt(cond)
    uncond_prompt = build_unconditioned_user_prompt()

    assert "128.4" in cond_prompt
    assert "2450" in cond_prompt
    assert "128.4" not in uncond_prompt

    raw_stdout = (
        "Loading model...\nbuild : b11539\n\n> "
        + uncond_prompt
        + "\nيا ليل سافر بين النجوم\nواحكي لنا قصة الغيوم\n\nExiting...\n"
    )
    parsed = parse_llama_cli_output(raw_stdout, uncond_prompt)
    assert parsed == "يا ليل سافر بين النجوم\nواحكي لنا قصة الغيوم"
