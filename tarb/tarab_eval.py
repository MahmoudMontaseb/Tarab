"""Supplementary Arabic lyrics evaluation using a pinned drelhaj/Tarab sample.

Tarab corpus text is used exclusively here for post-hoc structural comparison
and overlap flagging; it never enters retrieval, generator prompts, or training.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from tarb.features import sha256_file

TARAB_REPO_ID = "drelhaj/Tarab"
TARAB_PINNED_REVISION = "7a7792a4489a5804da35febed6dcf0987ae652cc"

_DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_ARABIC_OR_SPACE_RE = re.compile(r"[^\u0621-\u064A\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

NORMALIZATION_DESCRIPTION = (
    "Strip Arabic diacritics (U+064B-U+065F, U+0670) and tatweel (U+0640); "
    "unify Alef variants (أ/إ/آ/ٱ -> ا), Alef Maqsura (ى -> ي), Ta Marbuta (ة -> ه), "
    "Waw/Ya Hamza (ؤ -> و, ئ -> ي); remove non-Arabic characters; collapse whitespace."
)


def normalize_arabic_line(text: str) -> str:
    """Apply explicit deterministic Arabic normalization to a single line."""
    cleaned = _DIACRITICS_AND_TATWEEL_RE.sub("", str(text))
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    cleaned = _NON_ARABIC_OR_SPACE_RE.sub(" ", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def normalize_song_lines(song_text: str) -> list[str]:
    """Split song text into non-empty normalized Arabic lines."""
    lines = []
    for raw_line in str(song_text).splitlines():
        norm = normalize_arabic_line(raw_line)
        if norm:
            lines.append(norm)
    return lines


def compute_song_structure_metrics(song_text: str) -> dict[str, Any]:
    """Compute per-song line length and repetition metrics on normalized Arabic text."""
    lines = normalize_song_lines(song_text)
    if not lines:
        return {
            "line_count": 0,
            "total_words": 0,
            "mean_words_per_line": 0.0,
            "mean_chars_per_line": 0.0,
            "line_repetition_rate": 0.0,
            "token_repetition_rate": 0.0,
            "trigram_repetition_rate": 0.0,
        }

    line_word_counts = [len(line.split()) for line in lines]
    line_char_counts = [len(line) for line in lines]
    tokens = [tok for line in lines for tok in line.split()]

    unique_lines = len(set(lines))
    line_rep = 1.0 - (unique_lines / float(len(lines)))

    total_words = len(tokens)
    token_rep = 1.0 - (len(set(tokens)) / float(total_words)) if total_words > 0 else 0.0

    if total_words >= 3:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(total_words - 2)]
        trigram_rep = 1.0 - (len(set(trigrams)) / float(len(trigrams)))
    else:
        trigram_rep = 0.0

    return {
        "line_count": int(len(lines)),
        "total_words": int(total_words),
        "mean_words_per_line": float(np.mean(line_word_counts)),
        "mean_chars_per_line": float(np.mean(line_char_counts)),
        "line_repetition_rate": float(line_rep),
        "token_repetition_rate": float(token_rep),
        "trigram_repetition_rate": float(trigram_rep),
    }


def _summarize_metric_list(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n_songs": 0}
    summary: dict[str, Any] = {
        "n_songs": int(len(records)),
        "total_lines": int(sum(r["line_count"] for r in records)),
        "total_words": int(sum(r["total_words"] for r in records)),
    }
    for key in (
        "line_count",
        "mean_words_per_line",
        "mean_chars_per_line",
        "line_repetition_rate",
        "token_repetition_rate",
        "trigram_repetition_rate",
    ):
        vals = np.array([float(r[key]) for r in records], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p25": float(np.quantile(vals, 0.25)),
            "p75": float(np.quantile(vals, 0.75)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def build_frozen_tarab_reference_sample(
    tarab_csv: Path,
    output_json: Path,
    sample_size: int = 500,
    seed: int = 20261231,
    pinned_revision: str = TARAB_PINNED_REVISION,
) -> dict[str, Any]:
    """Reconstruct complete type=song works from Tarab, deduplicate, and freeze a reference sample."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    csv_path = Path(tarab_csv)
    csv_sha256 = sha256_file(csv_path)

    df = pd.read_csv(
        csv_path,
        usecols=["art_id", "verse_order", "verse_lyrics", "type", "dialect", "corpus_version"],
        low_memory=False,
    )
    total_rows = int(len(df))
    type_counts = df["type"].fillna("<missing>").astype(str).value_counts().to_dict()

    song_mask = df["type"].fillna("").astype(str).str.strip().str.lower() == "song"
    songs_rows = df.loc[song_mask].copy()
    songs_rows["art_id_num"] = pd.to_numeric(songs_rows["art_id"], errors="coerce")
    songs_rows["verse_order_num"] = pd.to_numeric(songs_rows["verse_order"], errors="coerce")
    valid_rows = songs_rows.dropna(subset=["art_id_num", "verse_order_num", "verse_lyrics"]).copy()
    valid_rows["art_id_int"] = valid_rows["art_id_num"].astype(int)
    valid_rows["verse_order_int"] = valid_rows["verse_order_num"].astype(int)
    valid_rows = valid_rows.sort_values(["art_id_int", "verse_order_int"], kind="mergesort")

    reconstructed_count = 0
    empty_after_norm = 0
    duplicate_works_removed = 0
    seen_hashes: set[str] = set()
    unique_songs: list[dict[str, Any]] = []

    for art_id, group in valid_rows.groupby("art_id_int", sort=True):
        reconstructed_count += 1
        full_text = "\n".join(str(v) for v in group["verse_lyrics"].tolist())
        norm_lines = normalize_song_lines(full_text)
        if not norm_lines:
            empty_after_norm += 1
            continue
        norm_joined = "\n".join(norm_lines)
        work_hash = hashlib.sha256(norm_joined.encode("utf-8")).hexdigest()
        if work_hash in seen_hashes:
            duplicate_works_removed += 1
            continue
        seen_hashes.add(work_hash)
        unique_songs.append(
            {
                "art_id": int(art_id),
                "dialect": str(group["dialect"].iloc[0]) if pd.notna(group["dialect"].iloc[0]) else "",
                "corpus_version": (
                    str(group["corpus_version"].iloc[0])
                    if pd.notna(group["corpus_version"].iloc[0])
                    else ""
                ),
                "normalized_work_sha256": work_hash,
                "normalized_text": norm_joined,
            }
        )

    effective_n = min(int(sample_size), len(unique_songs))
    rng = np.random.default_rng(int(seed))
    picked_indices = sorted(
        int(i) for i in rng.choice(len(unique_songs), size=effective_n, replace=False)
    )
    frozen_sample = [unique_songs[i] for i in picked_indices]

    sample_payload = {
        "repo_id": TARAB_REPO_ID,
        "pinned_revision": pinned_revision,
        "source_csv_sha256": csv_sha256,
        "normalization": NORMALIZATION_DESCRIPTION,
        "selection_seed": int(seed),
        "denominators": {
            "total_csv_rows": total_rows,
            "type_row_counts": {str(k): int(v) for k, v in type_counts.items()},
            "type_song_rows": int(len(songs_rows)),
            "valid_type_song_rows": int(len(valid_rows)),
            "reconstructed_songs_by_art_id": int(reconstructed_count),
            "empty_after_normalization_dropped": int(empty_after_norm),
            "duplicate_works_removed": int(duplicate_works_removed),
            "unique_deduplicated_songs": int(len(unique_songs)),
            "frozen_reference_sample_size": int(len(frozen_sample)),
        },
        "sample_songs": frozen_sample,
    }
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(sample_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return sample_payload


def _build_reference_ngram_positions(
    ref_songs: list[dict[str, Any]],
    min_phrase_words: int,
) -> dict[tuple[str, ...], list[tuple[int, int]]]:
    """Map each normalized reference n-gram to its exact `(art_id, token_start)` occurrences."""
    index: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for song in ref_songs:
        art_id = int(song["art_id"])
        tokens = song["normalized_text"].split()
        for ref_start in range(len(tokens) - min_phrase_words + 1):
            gram = tuple(tokens[ref_start : ref_start + min_phrase_words])
            index.setdefault(gram, []).append((art_id, ref_start))
    return index


def find_long_phrase_matches(
    generated_text: str,
    ref_ngram_positions: dict[tuple[str, ...], list[tuple[int, int]]],
    min_phrase_words: int = 5,
) -> list[dict[str, Any]]:
    """Flag true contiguous normalized word matches (>= min_phrase_words) in reference songs.

    Spans are merged only along the same `(art_id, ref_start - gen_start)` diagonal so
    disjoint or non-contiguous reference n-grams can never be fused into a false phrase.
    """
    if min_phrase_words < 1:
        raise ValueError("min_phrase_words must be >= 1")
    lines = normalize_song_lines(generated_text)
    tokens = [tok for line in lines for tok in line.split()]
    if len(tokens) < min_phrase_words:
        return []

    spans_by_diag: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for gen_start in range(len(tokens) - min_phrase_words + 1):
        gram = tuple(tokens[gen_start : gen_start + min_phrase_words])
        hits = ref_ngram_positions.get(gram)
        if not hits:
            continue
        for ref_id, ref_start in hits:
            diag_key = (ref_id, ref_start - gen_start)
            spans_by_diag.setdefault(diag_key, []).append(
                (gen_start, gen_start + min_phrase_words)
            )

    seen_flags: set[tuple[int, int, int]] = set()
    flags: list[dict[str, Any]] = []
    for (ref_id, _offset) in sorted(spans_by_diag):
        merged: list[tuple[int, int]] = []
        for s, e in sorted(spans_by_diag[(ref_id, _offset)]):
            if merged and s < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        for s, e in merged:
            dedup_key = (ref_id, s, e)
            if dedup_key in seen_flags:
                continue
            seen_flags.add(dedup_key)
            flags.append(
                {
                    "matched_phrase_normalized": " ".join(tokens[s:e]),
                    "word_length": int(e - s),
                    "reference_art_id": int(ref_id),
                    "review_status": "flagged_for_manual_review",
                }
            )
    return flags


def evaluate_lyrics_against_tarab(
    generated_lyrics_json: Path,
    frozen_reference_json: Path,
    output_json: Path,
    min_phrase_words: int = 5,
) -> dict[str, Any]:
    """Compare generated lyrics against the frozen Tarab reference sample and flag phrase overlap."""
    if min_phrase_words < 1:
        raise ValueError("min_phrase_words must be >= 1")
    gen_doc = json.loads(Path(generated_lyrics_json).read_text(encoding="utf-8"))
    ref_doc = json.loads(Path(frozen_reference_json).read_text(encoding="utf-8"))
    ref_songs = ref_doc["sample_songs"]

    ref_metrics = [compute_song_structure_metrics(song["normalized_text"]) for song in ref_songs]
    ref_ngram_positions = _build_reference_ngram_positions(ref_songs, min_phrase_words)

    cond_metrics: list[dict[str, Any]] = []
    uncond_metrics: list[dict[str, Any]] = []
    phrase_flags: list[dict[str, Any]] = []

    for entry in gen_doc.get("generations", []):
        text = str(entry.get("lyrics_text", ""))
        mode = str(entry.get("mode", "conditioned"))
        metrics = compute_song_structure_metrics(text)
        if mode == "conditioned":
            cond_metrics.append(metrics)
        else:
            uncond_metrics.append(metrics)

        matches = find_long_phrase_matches(
            text, ref_ngram_positions, min_phrase_words=min_phrase_words
        )
        for match in matches:
            phrase_flags.append(
                {
                    "track_id": int(entry["track_id"]),
                    "mode": mode,
                    **match,
                }
            )

    eval_payload = {
        "scope_note": (
            "These measures describe textual structure (per-song line length and repetition) and "
            "normalized contiguous n-gram overlap within the frozen drelhaj/Tarab reference sample. "
            "They do not measure poetic quality or acoustic alignment (which require blinded human judgment)."
        ),
        "reference_corpus": {
            "repo_id": ref_doc["repo_id"],
            "pinned_revision": ref_doc["pinned_revision"],
            "source_csv_sha256": ref_doc["source_csv_sha256"],
            "denominators": ref_doc["denominators"],
        },
        "normalization": ref_doc["normalization"],
        "min_phrase_words_flagged": int(min_phrase_words),
        "structure_comparison": {
            "tarab_reference_sample": _summarize_metric_list(ref_metrics),
            "generated_conditioned": _summarize_metric_list(cond_metrics),
            "generated_unconditioned": _summarize_metric_list(uncond_metrics),
        },
        "long_phrase_overlap_flags": {
            "total_generated_songs_checked": int(len(cond_metrics) + len(uncond_metrics)),
            "reference_sample_songs_indexed": int(len(ref_songs)),
            "flagged_matches_count": int(len(phrase_flags)),
            "flags": phrase_flags,
        },
        "human_judgments_collected": False,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return eval_payload
