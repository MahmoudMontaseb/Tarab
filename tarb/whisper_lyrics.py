"""Offline VAD-routed faster-whisper vocal lyrics transcription with anti-hallucination gates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
import unicodedata

from tarb.lyrics import GenerationBusyError, validate_language

logger = logging.getLogger(__name__)

WHISPER_MODEL_ID = "Systran/faster-whisper-small"
WHISPER_SCHEMA_VERSION = "whisper_music_v5"

_NOISE_TAG_RE = re.compile(
    r"[\[\(\*]\s*(?:music|instrumental|applause|singing|silence|موسيقى)\s*[\]\)\*]",
    re.IGNORECASE,
)
_STANDALONE_NOISE_RE = re.compile(
    r"^(?:music|instrumental|applause|silence|audio|موسيقى)[.!؟\s]*$",
    re.IGNORECASE,
)
_MUSIC_NOTES_RE = re.compile(r"[♪♫♬♩]+")
_WHITESPACE_RE = re.compile(r"\s+")

_HALLUCINATION_SUBSTRINGS: tuple[str, ...] = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subscribe to the channel",
    "subtitles by",
    "captions by",
    "amara.org",
    "شكرا للمشاهدة",
    "اشترك في القناة",
)

_MAX_NO_SPEECH_PROB = 0.94
_HIGH_NO_SPEECH_PROB = 0.78
_HIGH_NSP_MIN_LOGPROB = -1.25
_MIN_AVG_LOGPROB = -1.75
_MAX_COMPRESSION_RATIO = 2.4
_MIN_VOCAL_WORDS = 4
_MIN_UNIQUE_WORDS = 3
_MIN_VOCAL_DURATION_S = 1.2
_DETECTOR_VERSION = "v6_multipass"


@dataclass(frozen=True)
class WhisperWordTiming:
    """Word-level start/end timestamp (seconds) for Spotify-style live lyric sync."""

    start_s: float
    end_s: float
    word: str


@dataclass(frozen=True)
class WhisperSegmentInfo:
    """Measured acoustic & confidence attributes for a single speech segment."""

    start_s: float
    end_s: float
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = -0.2
    compression_ratio: float = 1.0
    words: tuple[WhisperWordTiming, ...] = ()


@dataclass(frozen=True)
class WhisperVocalsResult:
    """Validated vocal transcription outcome after hallucination filtering."""

    has_vocals: bool
    detected_language: str
    lyrics_text: str
    vocal_duration_s: float
    word_count: int
    reason: str
    synced_lines: tuple[dict[str, Any], ...] = ()


def _clean_segment_text(raw_text: str) -> str:
    without_tags = _NOISE_TAG_RE.sub(" ", raw_text)
    without_notes = _MUSIC_NOTES_RE.sub(" ", without_tags)
    cleaned = _WHITESPACE_RE.sub(" ", without_notes).strip(" -–—\t\r\n")
    if _STANDALONE_NOISE_RE.match(cleaned):
        return ""
    return cleaned


def _is_hallucination_phrase(cleaned_text: str) -> bool:
    lowered = cleaned_text.lower()
    return any(marker in lowered for marker in _HALLUCINATION_SUBSTRINGS)


def _extract_letter_words(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            current.append(ch)
        elif current:
            words.append("".join(current))
            current.clear()
    if current:
        words.append("".join(current))
    return words


def _extract_valid_lyric_line(seg: WhisperSegmentInfo) -> str:
    if seg.no_speech_prob > _MAX_NO_SPEECH_PROB:
        return ""
    if seg.no_speech_prob > _HIGH_NO_SPEECH_PROB and seg.avg_logprob < _HIGH_NSP_MIN_LOGPROB:
        return ""
    if seg.avg_logprob < _MIN_AVG_LOGPROB or seg.compression_ratio > _MAX_COMPRESSION_RATIO:
        return ""
    cleaned = _clean_segment_text(seg.text)
    if not cleaned or _is_hallucination_phrase(cleaned):
        return ""
    return cleaned


def _serialize_segment_words(seg: WhisperSegmentInfo) -> list[dict[str, Any]]:
    words_out: list[dict[str, Any]] = []
    for wt in seg.words:
        cleaned_word = _clean_segment_text(wt.word)
        if not cleaned_word:
            continue
        start_s = round(max(0.0, float(wt.start_s)), 2)
        end_s = round(max(start_s, float(wt.end_s)), 2)
        words_out.append({"s": start_s, "e": end_s, "w": cleaned_word})
    return words_out


def evaluate_vocal_segments(
    segments: Sequence[WhisperSegmentInfo],
    detected_language: str,
) -> WhisperVocalsResult:
    """Filter segments against hallucination/noise gates and build timed lyric lines."""
    lang = (detected_language or "").strip().lower()
    lines: list[str] = []
    synced: list[dict[str, Any]] = []
    vocal_dur = 0.0

    for seg in segments:
        cleaned = _extract_valid_lyric_line(seg)
        if not cleaned:
            continue
        start_s = round(max(0.0, float(seg.start_s)), 2)
        end_s = round(max(start_s, float(seg.end_s)), 2)
        lines.append(cleaned)
        synced.append(
            {
                "start_s": start_s,
                "end_s": end_s,
                "text": cleaned,
                "words": _serialize_segment_words(seg),
            }
        )
        vocal_dur += max(0.0, end_s - start_s)

    if not lines:
        return WhisperVocalsResult(False, lang, "", 0.0, 0, "no_vad_vocals")

    joined = "\n".join(lines)
    words = _extract_letter_words(joined)
    unique_count = len({w.lower() for w in words})
    if len(words) < _MIN_VOCAL_WORDS or unique_count < _MIN_UNIQUE_WORDS or vocal_dur < _MIN_VOCAL_DURATION_S:
        return WhisperVocalsResult(
            False, lang, "", round(vocal_dur, 2), len(words), "insufficient_vocal_speech"
        )
    return WhisperVocalsResult(
        True, lang, joined, round(vocal_dur, 2), len(words), "ok", tuple(synced)
    )


def _script_ratios(text: str) -> tuple[float, float]:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return 0.0, 0.0
    arabic = sum(1 for ch in letters if 0x0600 <= ord(ch) <= 0x06FF)
    latin = sum(1 for ch in letters if ch.isascii() and ch.isalpha())
    total = float(len(letters))
    return arabic / total, latin / total


def probe_matches_language(probe: dict[str, Any], requested_language: str) -> bool:
    """Return True if a vocal probe contains clean dominant-script vocals in `requested_language`."""
    lang = validate_language(requested_language)
    if not probe.get("has_vocals"):
        return False
    arabic_ratio, latin_ratio = _script_ratios(str(probe.get("lyrics_text") or ""))
    if lang == "ar":
        return arabic_ratio >= 0.70
    return latin_ratio >= 0.85 and arabic_ratio == 0.0


def format_transcribed_record(
    probe: dict[str, Any],
    language: str,
    track_id: int | None = None,
) -> dict[str, Any]:
    """Convert a vocal probe dictionary into a dashboard lyric record (`mode: 'transcribed'`)."""
    return {
        "mode": "transcribed",
        "track_id": track_id,
        "language": validate_language(language),
        "detected_language": probe.get("detected_language", language),
        "model_id": probe.get("model_id", WHISPER_MODEL_ID),
        "lyrics_text": probe["lyrics_text"],
        "synced_lines": probe.get("synced_lines", []),
        "vocal_duration_s": probe.get("vocal_duration_s", 0.0),
        "word_count": probe.get("word_count", 0),
        "latency_seconds": probe.get("latency_seconds", 0.0),
        "generated_at_utc": probe.get("generated_at_utc", ""),
    }


def _select_device_and_compute() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            if sys.platform == "win32":
                ctypes.WinDLL("cublas64_12.dll")
            else:
                ctypes.CDLL("libcublas.so.12")
            return "cuda", "float16"
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    return "cpu", "int8"


class WhisperLyricsTranscriber:
    """Single-flight 100% offline faster-whisper transcriber with VAD routing."""

    def __init__(
        self, model_dir: Path, cache_dir: Path | None = None, allow_prefetch: bool = False
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self.allow_prefetch = bool(allow_prefetch)
        self._lock = threading.Lock()
        self._mem_lock = threading.Lock()
        self._probe_mem_cache: dict[int, dict[str, Any]] = {}
        self._prefetch_lock = threading.Lock()
        self._priority_queue: list[tuple[int, Path]] = []
        self._catalog_queue: list[tuple[int, Path]] = []
        self._fallback_synthesizer: Callable[[int], None] | None = None
        self._post_probe_handler: Callable[[int, dict[str, Any]], None] | None = None
        self._prefetch_running = False
        self._in_prefetch = False
        self._foreground_waiting = 0
        self._stop_event = threading.Event()
        self._model: Any = None
        self._device_label = "unloaded"

    def close(self) -> None:
        """Signal the background prefetch thread to stop cleanly."""
        self._stop_event.set()

    @property
    def is_ready(self) -> bool:
        return (self.model_dir / "model.bin").is_file() and (self.model_dir / "config.json").is_file()

    @property
    def is_busy(self) -> bool:
        return self._lock.locked()

    def _probe_cache_path(self, track_id: int) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"whisper_{int(track_id):06d}_{WHISPER_SCHEMA_VERSION}.json"

    def get_cached_probe(self, track_id: int) -> dict[str, Any] | None:
        tid = int(track_id)
        with self._mem_lock:
            mem_hit = self._probe_mem_cache.get(tid)
        if mem_hit is not None:
            return mem_hit

        path = self._probe_cache_path(tid)
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("schema") != WHISPER_SCHEMA_VERSION:
            return None
        # Re-check older negative probes once with the upgraded v6 multi-pass vocal detector
        if not payload.get("has_vocals") and payload.get("detector") != _DETECTOR_VERSION:
            return None
        with self._mem_lock:
            self._probe_mem_cache[tid] = payload
        return payload

    def get_cached_for_language(self, track_id: int, language: str) -> dict[str, Any] | None:
        probe = self.get_cached_probe(track_id)
        if probe is not None and probe_matches_language(probe, language):
            return format_transcribed_record(probe, language=language, track_id=int(track_id))
        return None

    def _load_whisper_model(self, device: str, compute_type: str) -> Any:
        from faster_whisper import WhisperModel

        kwargs: dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
            "local_files_only": True,
        }
        if device == "cpu":
            kwargs["cpu_threads"] = 6
        self._model = WhisperModel(str(self.model_dir), **kwargs)
        self._device_label = f"{device}:{compute_type}"
        return self._model

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.is_ready:
            raise FileNotFoundError(f"Offline Whisper model directory not found: {self.model_dir}")

        device, compute_type = _select_device_and_compute()
        try:
            return self._load_whisper_model(device, compute_type)
        except RuntimeError:
            return self._load_whisper_model("cpu", "int8")

    @staticmethod
    def _collect_segments(segments_iter: Any, info: Any) -> tuple[list[WhisperSegmentInfo], str]:
        collected: list[WhisperSegmentInfo] = []
        for seg in segments_iter:
            raw_words = getattr(seg, "words", None) or ()
            word_timings = tuple(
                WhisperWordTiming(
                    start_s=float(w.start),
                    end_s=float(w.end),
                    word=str(w.word),
                )
                for w in raw_words
                if getattr(w, "word", None) is not None
            )
            collected.append(
                WhisperSegmentInfo(
                    start_s=float(seg.start),
                    end_s=float(seg.end),
                    text=str(seg.text),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0)),
                    avg_logprob=float(getattr(seg, "avg_logprob", -0.2)),
                    compression_ratio=float(getattr(seg, "compression_ratio", 1.0)),
                    words=word_timings,
                )
            )
        return collected, str(getattr(info, "language", "") or "")

    def _decode_full_window(
        self, model: Any, audio_path: Path
    ) -> tuple[list[WhisperSegmentInfo], str]:
        segments_iter, info = model.transcribe(
            str(audio_path),
            beam_size=1,
            best_of=1,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.95,
            log_prob_threshold=-1.75,
        )
        return self._collect_segments(segments_iter, info)

    def _decode_vad_window(
        self,
        model: Any,
        audio_path: Path,
        *,
        language: str | None = None,
        beam_size: int = 1,
        vad_threshold: float = 0.20,
    ) -> tuple[list[WhisperSegmentInfo], str]:
        kwargs: dict[str, Any] = {
            "beam_size": beam_size,
            "best_of": 1,
            "vad_filter": True,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.96,
            "log_prob_threshold": -1.75,
            "vad_parameters": {
                "threshold": vad_threshold,
                "min_silence_duration_ms": 220,
                "speech_pad_ms": 320,
            },
        }
        if language:
            kwargs["language"] = language
        segments_iter, info = model.transcribe(str(audio_path), **kwargs)
        return self._collect_segments(segments_iter, info)

    def _transcribe_once(self, model: Any, audio_path: Path) -> tuple[list[WhisperSegmentInfo], str]:
        # Pass 1: full 30s music window (catches clear vocals sung over dense instruments)
        segs, lang = self._decode_full_window(model, audio_path)
        if evaluate_vocal_segments(segs, lang).has_vocals:
            return segs, lang
        # Pass 2: always run VAD isolation when Pass 1 missed (e.g., loud instrumental intro)
        vad_segs, vad_lang = self._decode_vad_window(model, audio_path, vad_threshold=0.20)
        if evaluate_vocal_segments(vad_segs, vad_lang).has_vocals:
            return vad_segs, vad_lang
        # Pass 3: English vocal-focused beam search for sung hooks buried under heavy mixes
        en_segs, en_lang = self._decode_vad_window(
            model, audio_path, language="en", beam_size=2, vad_threshold=0.16
        )
        if evaluate_vocal_segments(en_segs, en_lang or "en").has_vocals:
            return en_segs, en_lang or "en"
        return vad_segs or segs, vad_lang or lang

    def _run_whisper_on_file(self, audio_path: Path) -> tuple[list[WhisperSegmentInfo], str]:
        model = self._ensure_model()
        try:
            return self._transcribe_once(model, audio_path)
        except RuntimeError:
            if self._device_label.startswith("cuda"):
                cpu_model = self._load_whisper_model("cpu", "int8")
                return self._transcribe_once(cpu_model, audio_path)
            raise

    def _build_probe_dict(self, audio_path: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_segments, detected_lang = self._run_whisper_on_file(audio_path)
        elapsed = round(float(time.perf_counter() - t0), 4)
        outcome = evaluate_vocal_segments(raw_segments, detected_lang)
        return {
            "schema": WHISPER_SCHEMA_VERSION,
            "detector": _DETECTOR_VERSION,
            "model_id": WHISPER_MODEL_ID,
            "runtime": self._device_label,
            "has_vocals": outcome.has_vocals,
            "detected_language": outcome.detected_language,
            "lyrics_text": outcome.lyrics_text,
            "synced_lines": list(outcome.synced_lines),
            "vocal_duration_s": outcome.vocal_duration_s,
            "word_count": outcome.word_count,
            "reason": outcome.reason,
            "latency_seconds": elapsed,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _write_probe_cache(self, tid: int, probe: dict[str, Any]) -> None:
        with self._mem_lock:
            self._probe_mem_cache[int(tid)] = probe
        cache_path = self._probe_cache_path(tid)
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.parent / f".{cache_path.name}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(probe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cache_path)

    def warmup_async(self) -> None:
        """Pre-load the CTranslate2 model in a background thread so the first track is fast."""
        if not self.is_ready:
            return

        def _warm() -> None:
            if not self._lock.acquire(blocking=False):
                return
            try:
                self._ensure_model()
            except (FileNotFoundError, RuntimeError, OSError):
                pass
            finally:
                self._lock.release()

        threading.Thread(target=_warm, name="tarb-whisper-warmup", daemon=True).start()

    def _ensure_prefetch_worker_locked(self) -> None:
        if self._prefetch_running:
            return
        self._prefetch_running = True
        threading.Thread(
            target=self._run_prefetch_loop, name="tarb-whisper-prefetch", daemon=True
        ).start()

    def schedule_prefetch(self, items: Sequence[tuple[int, Path]]) -> None:
        """Prioritize matched tracks in the idle background cache queue (preserving earlier tracks)."""
        if not self.allow_prefetch or not self.is_ready or self.cache_dir is None:
            return
        has_post = getattr(self, "_post_probe_handler", None) is not None
        uncached = [
            (int(tid), path)
            for tid, path in items
            if path.is_file() and (has_post or self.get_cached_probe(int(tid)) is None)
        ]
        if not uncached:
            return
        incoming_ids = {tid for tid, _ in uncached}
        with self._prefetch_lock:
            retained = [(tid, p) for tid, p in self._priority_queue if tid not in incoming_ids]
            self._priority_queue = uncached + retained
            self._ensure_prefetch_worker_locked()

    def start_catalog_prewarm(
        self,
        items: Sequence[tuple[int, Path]],
        fallback_synthesizer: Callable[[int], None] | None = None,
        post_probe_handler: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> None:
        """Continuously pre-cache lyrics across the entire catalog during idle server time."""
        if not self.allow_prefetch or not self.is_ready or self.cache_dir is None:
            return
        queued = [(int(tid), path) for tid, path in items]
        with self._prefetch_lock:
            self._fallback_synthesizer = fallback_synthesizer
            self._post_probe_handler = post_probe_handler
            self._catalog_queue = queued
            if not self._priority_queue and not self._catalog_queue:
                return
            self._ensure_prefetch_worker_locked()

    def _pop_next_prefetch_item(self) -> tuple[int, Path] | None:
        with self._prefetch_lock:
            if self._priority_queue:
                return self._priority_queue.pop(0)
            if self._catalog_queue:
                return self._catalog_queue.pop(0)
            self._prefetch_running = False
            return None

    def _is_foreground_waiting(self) -> bool:
        with self._prefetch_lock:
            return self._foreground_waiting > 0

    def _requeue_priority(self, item: tuple[int, Path]) -> None:
        with self._prefetch_lock:
            self._priority_queue.insert(0, item)

    def _run_prefetch_loop(self) -> None:
        # Yield briefly so the active track's foreground /api/generate_lyrics always acquires first.
        if self._stop_event.wait(1.2):
            return
        while not self._stop_event.is_set():
            if self._is_foreground_waiting():
                if self._stop_event.wait(0.35):
                    return
                continue
            nxt = self._pop_next_prefetch_item()
            if nxt is None:
                return
            tid, audio_path = nxt
            with self._prefetch_lock:
                post_handler = self._post_probe_handler
                fallback_synth = self._fallback_synthesizer
            cached_probe = self.get_cached_probe(tid)
            if cached_probe is not None:
                if post_handler is not None and not self._is_foreground_waiting():
                    try:
                        post_handler(tid, cached_probe)
                    except (GenerationBusyError, RuntimeError, OSError) as exc:
                        logger.debug("Background post-probe handler skipped for %s: %s", tid, exc)
                if self._stop_event.wait(0.05):
                    return
                continue
            if not audio_path.is_file():
                continue
            if not self._lock.acquire(blocking=False):
                self._requeue_priority(nxt)
                if self._stop_event.wait(0.4):
                    return
                continue
            with self._prefetch_lock:
                self._in_prefetch = True
            probe: dict[str, Any] | None = None
            try:
                if self.get_cached_probe(tid) is None:
                    probe = self._build_probe_dict(audio_path)
                    self._write_probe_cache(tid, probe)
            except (FileNotFoundError, RuntimeError, OSError) as exc:
                logger.debug("Background Whisper probe skipped for %s: %s", tid, exc)
                probe = None
            finally:
                with self._prefetch_lock:
                    self._in_prefetch = False
                self._lock.release()

            if probe is not None and not self._is_foreground_waiting():
                if post_handler is not None:
                    try:
                        post_handler(tid, probe)
                    except (GenerationBusyError, RuntimeError, OSError) as exc:
                        logger.debug("Background post-probe handler skipped for %s: %s", tid, exc)
                elif not probe_matches_language(probe, "en") and fallback_synth is not None:
                    try:
                        fallback_synth(tid)
                    except (GenerationBusyError, RuntimeError, OSError) as exc:
                        logger.debug("Background fallback synthesis skipped for %s: %s", tid, exc)
            if self._stop_event.wait(0.05):
                return

    def _acquire_foreground_lock(self) -> None:
        with self._prefetch_lock:
            self._foreground_waiting += 1
            in_prefetch = self._in_prefetch
        try:
            acquired = self._lock.acquire(blocking=False)
            if not acquired and in_prefetch:
                acquired = self._lock.acquire(timeout=12.0)
            if not acquired:
                raise GenerationBusyError("Offline Whisper transcription is already running.")
        finally:
            with self._prefetch_lock:
                self._foreground_waiting -= 1

    def probe_catalog_track(
        self,
        track_id: int,
        audio_path: Path,
        regenerate: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Probe a catalog MP3 for sung vocals with disk caching and single-flight locking."""
        tid = int(track_id)
        if not regenerate:
            cached = self.get_cached_probe(tid)
            if cached is not None:
                return cached, True

        if not audio_path.is_file():
            raise FileNotFoundError(f"Catalog audio file not found: {audio_path}")

        self._acquire_foreground_lock()
        try:
            if not regenerate:
                cached = self.get_cached_probe(tid)
                if cached is not None:
                    return cached, True
            probe = self._build_probe_dict(audio_path)
            self._write_probe_cache(tid, probe)
            return probe, False
        finally:
            self._lock.release()

    def probe_uploaded_bytes(self, raw_bytes: bytes, suffix: str) -> dict[str, Any]:
        """Probe an in-memory uploaded clip inside an ephemeral temp directory (zero disk persistence)."""
        self._acquire_foreground_lock()
        try:
            with tempfile.TemporaryDirectory(prefix="tarb_whisper_") as tmp_dir:
                clip_path = Path(tmp_dir) / f"clip{suffix}"
                clip_path.write_bytes(raw_bytes)
                return self._build_probe_dict(clip_path)
        finally:
            self._lock.release()
