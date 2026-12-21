"""Offline lyric generation and synced EN/AR translation via persistent GPU llama-server (with llama-cli fallback)."""

from __future__ import annotations

import atexit
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence
import unicodedata
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from tarb.schema import ExtractionSettings, SCHEMA_VERSION

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_MODEL_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
DEFAULT_MODEL_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"


def _discover_default_model_path() -> Path:
    env_val = os.environ.get("TARB_LLM_MODEL_PATH", "").strip()
    if env_val:
        return Path(env_val)
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "models" / DEFAULT_MODEL_FILENAME,
        repo_root.parent / "data" / "models" / DEFAULT_MODEL_FILENAME,
        Path.home() / "Models" / "GradPro" / DEFAULT_MODEL_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _discover_default_llama_cli_path() -> Path:
    env_val = os.environ.get("TARB_LLAMA_CLI_PATH", "").strip()
    if env_val:
        return Path(env_val)
    exe_name = "llama-cli.exe" if sys.platform == "win32" else "llama-cli"
    repo_gpu_cli = Path(__file__).resolve().parent.parent / "bin_gpu" / exe_name
    if repo_gpu_cli.is_file():
        return repo_gpu_cli
    on_path = shutil.which(exe_name) or shutil.which("llama-cli")
    if on_path:
        return Path(on_path)
    tools_root = Path.home() / "AppData" / "Local" / "GradProTools"
    if tools_root.is_dir():
        for match in sorted(tools_root.glob(f"llama-*/{exe_name}"), reverse=True):
            if match.is_file():
                return match
    return repo_gpu_cli


DEFAULT_MODEL_PATH = _discover_default_model_path()
DEFAULT_LLAMA_CLI_PATH = _discover_default_llama_cli_path()

LEGACY_M5_PROMPT_VERSION = "songdna_arabic_m5_v1"
V2_PROMPT_VERSION = "songdna_acoustic_v2"
PROMPT_VERSION = "songdna_acoustic_v3"
TRANSLATION_PROMPT_VERSION = "lyric_translation_v3"
ALLOWED_LANGUAGES: tuple[str, ...] = ("en", "ar")
DEFAULT_MAX_ATTEMPTS = 3
MIN_LYRIC_LINES = 8
MAX_LYRIC_LINES = 12

# GBNF grammar restricting Arabic output strictly to Arabic letters, spaces, newlines, and basic punctuation.
ARABIC_LYRICS_GBNF = (
    'root ::= stanza ("\\n" "\\n"? stanza)* "\\n"?\n'
    'stanza ::= line ("\\n" line)*\n'
    'line ::= [\\u0621-\\u063A\\u0641-\\u064A\\u064B-\\u0652\\u0671] '
    '[\\u0621-\\u063A\\u0641-\\u064A\\u064B-\\u0652\\u0671 ،؛؟.!,\\-]*\n'
)

# GBNF grammar for numbered line-by-line Arabic lyric translation (zero Latin/CJK token leaks).
ARABIC_TRANSLATION_GBNF = (
    'root ::= line ("\\n" line)* "\\n"?\n'
    'line ::= ([0-9]+ ". ")? [\\u0621-\\u063A\\u0641-\\u064A\\u064B-\\u0652\\u0671] '
    '[\\u0621-\\u063A\\u0641-\\u064A\\u064B-\\u0652\\u0671 ،؛؟.!,"\\-]*\n'
)

_EN_SECTION_LABEL_RE = re.compile(
    r"^\s*(?:[\[\(\*\#\-]+\s*)?"
    r"(?:verse|chorus|pre[-\s]?chorus|bridge|outro|intro|hook|refrain|title|stanza|part)"
    r"(?:\s+(?:\d+|[ivx]+))?"
    r"(?:\s*[\]\)\*\#]+)?"
    r"\s*(?::.*)?$",
    flags=re.IGNORECASE,
)

_AR_SECTION_LABEL_RE = re.compile(
    r"^\s*(?:[\[\(\*\#\-]+\s*)?"
    r"(?:العنوان|عنوان|المقطع|مقطع|الكورس|كورس|اللازمة|لازمة|البيت|بيت|الختام|ختام|المقدمة|مقدمة|الجسر|الكوبليه|كوبليه|المذهب|مذهب)"
    r"(?:\s+(?:الأول|الثاني|الثالث|الرابع|الأولى|الثانية|[\d٠-٩]+))?"
    r"(?:\s*[\]\)\*\#]+)?"
    r"\s*(?::.*)?$"
)

_LEGACY_M5_SYSTEM_PROMPT = (
    "أنت شاعر غنائي عربي مبدع. اكتب كلمات أغنية عربية أصلية فقط، "
    "من 8 إلى 12 سطراً شعرياً قصيراً متناغماً، بدون عنوان وبدون شرح أو مقدمات "
    "وبدون أي كلمات غير عربية."
)


class GenerationBusyError(RuntimeError):
    """Raised when a live offline generation is already running under single-flight lock."""


class LyricsValidationError(RuntimeError):
    """Raised when generated lyrics fail validation across all configured retry attempts."""

    def __init__(
        self,
        message: str,
        attempts: int,
        attempt_seeds: list[int],
        rejection_reasons: list[dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.attempts = int(attempts)
        self.attempt_seeds = list(attempt_seeds)
        self.rejection_reasons = list(rejection_reasons)


@dataclass(frozen=True)
class DecodingSettings:
    """Explicit generation decoding configuration logged with every lyric sample."""

    temperature: float = 0.75
    top_p: float = 0.90
    repetition_penalty: float = 1.12
    max_new_tokens: int = 200
    ctx_size: int = 1024
    threads: int = 6
    seed: int = 20261231

    def canonical_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def settings_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def validate_language(language: str) -> str:
    """Validate and normalize lyric output language (`en` or `ar`)."""
    lang = str(language).strip().lower()
    if lang not in ALLOWED_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {ALLOWED_LANGUAGES}")
    return lang


def extract_conditioning_values(feature_row: pd.Series) -> dict[str, float]:
    """Extract the 8 documented physical SongDNA conditioning values from a catalog row."""
    chroma_cols = [f"chroma_{i:02d}_mean" for i in range(12)]
    contrast_cols = [f"spectral_contrast_{i:02d}_mean" for i in range(7)]
    return {
        "tempo_bpm": float(feature_row["tempo_bpm"]),
        "rms_mean": float(feature_row["rms_mean"]),
        "rms_std": float(feature_row["rms_std"]),
        "spectral_centroid_mean_hz": float(feature_row["spectral_centroid_mean"]),
        "spectral_rolloff_mean_hz": float(feature_row["spectral_rolloff_mean"]),
        "zcr_mean": float(feature_row["zcr_mean"]),
        "chroma_mean": float(np.mean([float(feature_row[c]) for c in chroma_cols])),
        "spectral_contrast_mean_db": float(np.mean([float(feature_row[c]) for c in contrast_cols])),
    }


def _is_arabic_unicode_block(ch: str) -> bool:
    code = ord(ch)
    return 0x0600 <= code <= 0x06FF


def _non_arabic_letter_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if unicodedata.category(ch).startswith("L") and not _is_arabic_unicode_block(ch):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def _is_section_label_line(line: str, language: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _EN_SECTION_LABEL_RE.match(stripped):
        return True
    if language == "ar" and _AR_SECTION_LABEL_RE.match(stripped):
        return True
    return False


def validate_generated_lyrics(text: str, language: str) -> list[str]:
    """Validate generated lyrics; return empty list when valid or explicit rejection reasons."""
    lang = validate_language(language)
    normalized = text.replace("\r\n", "\n")
    non_empty_lines = [ln.strip() for ln in normalized.splitlines() if ln.strip()]
    reasons: list[str] = []

    line_count = len(non_empty_lines)
    if line_count < MIN_LYRIC_LINES or line_count > MAX_LYRIC_LINES:
        reasons.append(
            f"line_count_out_of_range:{line_count} (expected {MIN_LYRIC_LINES}..{MAX_LYRIC_LINES})"
        )

    label_lines = [ln for ln in non_empty_lines if _is_section_label_line(ln, lang)]
    if label_lines:
        reasons.append(f"section_label_detected:{label_lines[:3]}")

    if lang == "ar":
        bad_tokens = _non_arabic_letter_tokens(normalized)
        if bad_tokens:
            reasons.append(f"non_arabic_letters_detected:{bad_tokens[:10]}")
        has_arabic_letter = any(
            unicodedata.category(ch).startswith("L") and _is_arabic_unicode_block(ch)
            for ch in normalized
        )
        if not has_arabic_letter:
            reasons.append("missing_arabic_letters")

    return reasons


def build_v3_system_prompt(language: str) -> str:
    """Build `songdna_acoustic_v3` system prompt (English in English, Arabic in Arabic)."""
    lang = validate_language(language)
    if lang == "en":
        return (
            "You are a creative songwriter. Write original song lyrics in English only: "
            "8 to 12 short poetic lines arranged as two short verses and a short chorus. "
            "Output only the lyrics in English with no title, no section labels "
            "(never write Verse, Chorus, or Bridge), no commentary, and no other languages."
        )
    return (
        "أنت شاعر غنائي مبدع. اكتب كلمات أغنية أصلية باللغة العربية فقط: "
        "من 8 إلى 12 سطراً شعرياً قصيراً مرتبة في مقطعين قصيرين ولازمة قصيرة. "
        "أخرج كلمات الأغنية العربية فقط بدون عنوان وبدون عناوين مقاطع "
        "(لا تكتب المقطع أو اللازمة أو الكورس) وبدون شرح أو مقدمات "
        "وبدون أي لغات أو حروف غير عربية."
    )


def build_v3_acoustic_user_prompt(conditioning: dict[str, float], language: str) -> str:
    """Build `songdna_acoustic_v3` user prompt with strictly the 8 SongDNA physical values."""
    lang = validate_language(language)
    if lang == "en":
        return (
            "Write original English song lyrics (8 to 12 short poetic lines: two short verses and a short chorus) "
            "inspired strictly by these measured SongDNA acoustic features: "
            f"tempo {conditioning['tempo_bpm']:.1f} BPM, "
            f"RMS energy mean {conditioning['rms_mean']:.3f} (dynamic std {conditioning['rms_std']:.3f}), "
            f"spectral brightness centroid {conditioning['spectral_centroid_mean_hz']:.0f} Hz, "
            f"spectral rolloff {conditioning['spectral_rolloff_mean_hz']:.0f} Hz, "
            f"zero-crossing rate {conditioning['zcr_mean']:.4f}, "
            f"mean chroma harmony {conditioning['chroma_mean']:.3f}, "
            f"and mean spectral contrast {conditioning['spectral_contrast_mean_db']:.1f} dB. "
            "Output only the 8 to 12 English lyric lines with no title, no section labels, and no commentary."
        )
    return (
        "اكتب كلمات أغنية عربية أصلية (من 8 إلى 12 سطراً شعرياً قصيراً: مقطعان قصيران ولازمة قصيرة) "
        "مستوحاة حصراً من هذه الخصائص الصوتية المقاسة: "
        f"سرعة الإيقاع {conditioning['tempo_bpm']:.1f} نبضة/دقيقة، "
        f"متوسط شدة الطاقة الصوتية {conditioning['rms_mean']:.3f} (تباين ديناميكي {conditioning['rms_std']:.3f})، "
        f"سطوع الطيف {conditioning['spectral_centroid_mean_hz']:.0f} هرتز، "
        f"تردد التلاشي الطيفي {conditioning['spectral_rolloff_mean_hz']:.0f} هرتز، "
        f"معدل العبور الصفري {conditioning['zcr_mean']:.4f}، "
        f"متوسط التناغم النغمي {conditioning['chroma_mean']:.3f}، "
        f"ومتوسط التباين الطيفي {conditioning['spectral_contrast_mean_db']:.1f} ديسيبل. "
        "أخرج من 8 إلى 12 سطراً شعرياً بالعربية فقط بدون عنوان وبدون عناوين مقاطع وبدون أي تعليق."
    )


def build_v2_system_prompt(language: str) -> str:
    """Build the `songdna_acoustic_v2` system prompt (identical structure for EN and AR)."""
    lang = validate_language(language)
    lang_name = "English" if lang == "en" else "Arabic"
    return (
        f"You are a creative songwriter. Write original song lyrics in {lang_name} only: "
        "8 to 12 short poetic lines arranged as two short verses and a short chorus. "
        f"Output only the lyrics in {lang_name} with no title, no section labels, "
        "no commentary, and no other languages."
    )


def build_v2_acoustic_user_prompt(conditioning: dict[str, float], language: str) -> str:
    """Build the `songdna_acoustic_v2` user prompt using strictly the 8 SongDNA values."""
    lang = validate_language(language)
    lang_name = "English" if lang == "en" else "Arabic"
    return (
        f"Write original {lang_name} song lyrics (8 to 12 short poetic lines: two short verses and a short chorus) "
        "inspired strictly by these measured SongDNA acoustic features: "
        f"tempo {conditioning['tempo_bpm']:.1f} BPM, "
        f"RMS energy mean {conditioning['rms_mean']:.3f} (dynamic std {conditioning['rms_std']:.3f}), "
        f"spectral brightness centroid {conditioning['spectral_centroid_mean_hz']:.0f} Hz, "
        f"spectral rolloff {conditioning['spectral_rolloff_mean_hz']:.0f} Hz, "
        f"zero-crossing rate {conditioning['zcr_mean']:.4f}, "
        f"mean chroma harmony {conditioning['chroma_mean']:.3f}, "
        f"and mean spectral contrast {conditioning['spectral_contrast_mean_db']:.1f} dB. "
        f"Output only the {lang_name} lyrics with no commentary."
    )


def build_conditioned_user_prompt(conditioning: dict[str, float]) -> str:
    """Legacy M5 Arabic conditioned prompt preserved for reproducibility."""
    return (
        "اكتب كلمات أغنية عربية أصلية (8 إلى 12 سطراً) تعبّر عن الإحساس الصوتي "
        "لهذا المقطع الموسيقي وفق بصمته الصوتية المقاسة (SongDNA): "
        f"سرعة الإيقاع {conditioning['tempo_bpm']:.1f} نبضة/دقيقة، "
        f"شدة الطاقة {conditioning['rms_mean']:.3f} RMS (تباين {conditioning['rms_std']:.3f})، "
        f"سطوع الطيف {conditioning['spectral_centroid_mean_hz']:.0f} هرتز، "
        f"امتداد الترددات العليا {conditioning['spectral_rolloff_mean_hz']:.0f} هرتز، "
        f"معدل العبور الصفري {conditioning['zcr_mean']:.4f}، "
        f"متوسط التناغم النغمي {conditioning['chroma_mean']:.3f}، "
        f"والتباين الطيفي {conditioning['spectral_contrast_mean_db']:.1f} ديسيبل. "
        "أخرج الأسطر الشعرية العربية فقط دون أي نص إضافي."
    )


def build_unconditioned_user_prompt() -> str:
    """Legacy M5 Arabic unconditioned control prompt for blinded A/B comparison."""
    return (
        "اكتب كلمات أغنية عربية أصلية (8 إلى 12 سطراً) مناسبة لمقطوعة موسيقية. "
        "أخرج الأسطر الشعرية العربية فقط دون أي نص إضافي."
    )


def parse_llama_cli_output(stdout_text: str, user_prompt: str) -> str:
    """Extract only the generated assistant text from `llama-cli --single-turn --simple-io` stdout."""
    text = stdout_text.replace("\r\n", "\n")
    marker = f"> {user_prompt}"
    idx = text.rfind(marker)
    if idx != -1:
        body = text[idx + len(marker) :]
    else:
        lines = text.splitlines()
        prompt_line_idx = max((i for i, ln in enumerate(lines) if ln.startswith("> ")), default=-1)
        body = "\n".join(lines[prompt_line_idx + 1 :]) if prompt_line_idx >= 0 else text

    body = body.lstrip("\n")
    end_marker = "\nExiting..."
    end_idx = body.rfind(end_marker)
    if end_idx != -1:
        body = body[:end_idx]
    elif body.rstrip().endswith("Exiting..."):
        body = body.rstrip()[: -len("Exiting...")]

    return body.strip()


def load_receipt_metadata(model_path: Path) -> dict[str, Any]:
    """Load pinned model identity and SHA-256 from sibling `.receipt.json` when available."""
    receipt_path = model_path.with_suffix(".receipt.json")
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        return {
            "model_id": str(receipt.get("repository", DEFAULT_MODEL_ID)),
            "model_revision": str(receipt.get("revision", DEFAULT_MODEL_REVISION)),
            "model_filename": str(receipt.get("filename", model_path.name)),
            "model_sha256": str(receipt.get("sha256", "")),
            "runtime": receipt.get("runtime", {}),
        }
    return {
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": DEFAULT_MODEL_REVISION,
        "model_filename": model_path.name,
        "model_sha256": "",
        "runtime": {},
    }


def compute_lyrics_cache_key(
    track_id: int,
    language: str,
    model_sha256: str,
    songdna_settings_hash: str,
    decoding_settings_hash: str,
    prompt_version: str = PROMPT_VERSION,
    grammar_used: bool = False,
) -> str:
    """Compute deterministic SHA-256 cache key across track, language, model, and settings."""
    payload: dict[str, Any] = {
        "track_id": int(track_id),
        "language": validate_language(language),
        "model_sha256": str(model_sha256),
        "songdna_settings_hash": str(songdna_settings_hash),
        "decoding_settings_hash": str(decoding_settings_hash),
        "prompt_version": str(prompt_version),
    }
    if grammar_used:
        payload["grammar_sha256"] = hashlib.sha256(ARABIC_LYRICS_GBNF.encode("utf-8")).hexdigest()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _effective_seed_for_request(
    base_seed: int, track_id: int, language: str, attempt_index: int = 0
) -> int:
    suffix = "" if attempt_index == 0 else f":attempt={int(attempt_index)}"
    token = f"{int(base_seed)}:{int(track_id)}:{validate_language(language)}:{PROMPT_VERSION}{suffix}"
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def _run_llama_cli_once(
    llama_cli_path: Path,
    model_path: Path,
    system_prompt: str,
    user_prompt: str,
    decoding: DecodingSettings,
    track_seed: int,
    timeout_seconds: float = 180.0,
    grammar: str | None = None,
) -> str:
    """Invoke local llama-cli.exe strictly offline with shell=False and UTF-8 prompt files."""
    if not llama_cli_path.is_file():
        raise FileNotFoundError(f"llama-cli executable not found: {llama_cli_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Local GGUF model file not found: {model_path}")

    with tempfile.TemporaryDirectory(prefix="tarb_llama_") as tmpdir:
        sys_file = Path(tmpdir) / "system.txt"
        usr_file = Path(tmpdir) / "user.txt"
        sys_file.write_text(system_prompt, encoding="utf-8")
        usr_file.write_text(user_prompt, encoding="utf-8")

        argv = [
            str(llama_cli_path),
            "-m",
            str(model_path),
            "--device",
            "none",
            "--n-gpu-layers",
            "0",
            "--no-kv-offload",
            "--no-op-offload",
            "--fit",
            "off",
            "--ctx-size",
            str(decoding.ctx_size),
            "--threads",
            str(decoding.threads),
            "--threads-batch",
            str(decoding.threads),
            "--n-predict",
            str(decoding.max_new_tokens),
            "--temp",
            str(decoding.temperature),
            "--top-p",
            str(decoding.top_p),
            "--repeat-penalty",
            str(decoding.repetition_penalty),
            "--seed",
            str(track_seed),
            "--single-turn",
            "--simple-io",
            "--cache-ram",
            "0",
            "--ctx-checkpoints",
            "0",
            "--offline",
            "--jinja",
            "--no-display-prompt",
            "--no-show-timings",
            "--color",
            "off",
            "--log-colors",
            "off",
            "--system-prompt-file",
            str(sys_file),
            "--file",
            str(usr_file),
        ]
        if grammar is not None:
            grammar_file = Path(tmpdir) / "lyrics.gbnf"
            grammar_file.write_text(grammar, encoding="utf-8")
            argv.extend(["--grammar-file", str(grammar_file)])
        completed = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"llama-cli exited with code {completed.returncode}: {completed.stderr[-400:]}"
            )
        return parse_llama_cli_output(completed.stdout, user_prompt)


_LINE_PREFIX_RE = re.compile(r"^\s*(?:[\d٠-٩]+\s*[.):\-–—]|[-•*])\s*")


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _PersistentLlamaServer:
    """Keeps Qwen2.5-3B warm in GPU VRAM (RTX CUDA with CPU fallback) over 127.0.0.1."""

    def __init__(self, server_exe: Path, model_path: Path, threads: int = 8) -> None:
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.threads = max(4, int(threads))
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._start_lock = threading.Lock()
        self._backend_label = "unstarted"
        atexit.register(self.stop)

    def _is_healthy(self, port: int, timeout: float = 0.8) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError, TimeoutError):
            return False

    def _launch_with_layers(self, gpu_layers: int) -> bool:
        port = _pick_free_loopback_port()
        argv = [
            str(self.server_exe),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--n-gpu-layers",
            str(gpu_layers),
            "--ctx-size",
            "2048",
            "--threads",
            str(self.threads),
            "--parallel",
            "1",
            "--offline",
        ]
        if gpu_layers > 0:
            argv.extend(["--flash-attn", "auto"])
        else:
            argv.extend(["--device", "none"])
        proc = subprocess.Popen(
            argv,
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            if self._is_healthy(port):
                self._proc = proc
                self._port = port
                self._backend_label = "cuda" if gpu_layers > 0 else "cpu"
                return True
            time.sleep(0.25)
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
        return False

    def ensure_running(self) -> int:
        if self._proc is not None and self._proc.poll() is None and self._port is not None:
            if self._is_healthy(self._port, timeout=0.5):
                return self._port
        with self._start_lock:
            if self._proc is not None and self._proc.poll() is None and self._port is not None:
                if self._is_healthy(self._port, timeout=0.5):
                    return self._port
            self._stop_locked()
            if not self._launch_with_layers(99):
                if not self._launch_with_layers(0):
                    raise RuntimeError("Failed to start persistent local llama-server.")
            assert self._port is not None
            return self._port

    def chat_complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        decoding: DecodingSettings,
        track_seed: int,
        timeout_seconds: float,
        grammar: str | None = None,
    ) -> str:
        port = self.ensure_running()
        payload: dict[str, Any] = {
            "model": "local",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(decoding.temperature),
            "top_p": float(decoding.top_p),
            "repeat_penalty": float(decoding.repetition_penalty),
            "max_tokens": int(decoding.max_new_tokens),
            "seed": int(track_seed),
            "stream": False,
        }
        if grammar:
            payload["grammar"] = grammar
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        choices = doc.get("choices") or []
        if not choices:
            return ""
        content = ((choices[0].get("message") or {}).get("content")) or ""
        return str(content).strip()

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass

    def stop(self) -> None:
        with self._start_lock:
            self._stop_locked()


def build_translation_prompts(
    source_lines: Sequence[dict[str, Any]], target_lang: str
) -> tuple[str, str]:
    """Build strict line-aligned translation prompts for real transcribed song lyrics."""
    lang = validate_language(target_lang)
    numbered = "\n".join(
        f"{idx + 1}. {str(item.get('text') or '').strip()}"
        for idx, item in enumerate(source_lines)
        if str(item.get("text") or "").strip()
    )
    count = sum(1 for item in source_lines if str(item.get("text") or "").strip())
    if lang == "ar":
        system_prompt = (
            "أنت مترجم كلمات أغاني محترف. ترجم كل سطر من السطور الغنائية المرقّمة التالية "
            "إلى اللغة العربية الفصحى السلسة بدقة وأمانة كاملة لمعنى نفس السطر الأصلي وإحساسه. "
            "اكتب كل الأسماء والكلمات بالحروف العربية فقط ولا تترك أي كلمة أو حرف إنجليزي في الترجمة. "
            f"أخرج بالضبط {count} سطراً مرقّماً بنفس الترتيب (1. ... إلى {count}. ...) "
            "بدون أي مقدمات أو شروحات أو تعليقات."
        )
        user_prompt = f"ترجم هذه السطور الغنائية إلى العربية سطراً بسطر بدقة ({count} سطور):\n{numbered}"
        return system_prompt, user_prompt
    system_prompt = (
        "You are a professional lyric translator. Translate the following numbered song lines "
        "into natural, expressive English lyrics preserving meaning and rhythm. "
        f"Output exactly {count} numbered lines in the exact same order (1. ... to {count}. ...) "
        "with no explanations or extra text."
    )
    user_prompt = f"Translate these song lines into English line-by-line ({count} lines):\n{numbered}"
    return system_prompt, user_prompt


def align_translated_synced_lines(
    raw_output: str, source_lines: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Map translated text lines back onto the original vocal timestamps for live karaoke sync."""
    clean_source = [
        {
            "start_s": round(max(0.0, float(item.get("start_s", 0.0))), 2),
            "end_s": round(max(float(item.get("start_s", 0.0)), float(item.get("end_s", 0.0))), 2),
            "text": str(item.get("text") or "").strip(),
        }
        for item in source_lines
        if str(item.get("text") or "").strip()
    ]
    translated = [
        _LINE_PREFIX_RE.sub("", line).strip()
        for line in str(raw_output or "").splitlines()
        if _LINE_PREFIX_RE.sub("", line).strip()
    ]
    if not clean_source or not translated:
        return []

    if len(translated) == len(clean_source):
        return [
            {
                "start_s": src["start_s"],
                "end_s": src["end_s"],
                "text": tr,
                "words": [],
            }
            for src, tr in zip(clean_source, translated, strict=True)
        ]

    # Graceful proportional timestamp alignment if the LLM merged or split a line
    t_start = clean_source[0]["start_s"]
    t_end = max(t_start + 1.0, clean_source[-1]["end_s"])
    span = t_end - t_start
    n = len(translated)
    return [
        {
            "start_s": round(t_start + (idx / n) * span, 2),
            "end_s": round(t_start + ((idx + 1) / n) * span, 2),
            "text": tr,
            "words": [],
        }
        for idx, tr in enumerate(translated)
    ]


class LyricsDiskCache:
    """Deterministic per-key JSON disk cache with permanent in-memory read-through."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self._mem_lock = threading.Lock()
        self._mem_cache: dict[tuple[int, str, str], dict[str, Any]] = {}

    def _entry_path(self, track_id: int, language: str, cache_key: str) -> Path:
        lang = validate_language(language)
        return self.cache_dir / f"{int(track_id):06d}_{lang}_{cache_key[:16]}.json"

    def get(self, track_id: int, language: str, cache_key: str) -> dict[str, Any] | None:
        lang = validate_language(language)
        mem_key = (int(track_id), lang, cache_key)
        with self._mem_lock:
            cached = self._mem_cache.get(mem_key)
        if cached is not None:
            return cached

        path = self._entry_path(track_id, lang, cache_key)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict) or record.get("cache_key") != cache_key:
            return None
        if not isinstance(record.get("lyrics_text"), str):
            return None
        with self._mem_lock:
            self._mem_cache[mem_key] = record
        return record

    def get_latest_by_mode(
        self, track_id: int, language: str, expected_mode: str
    ) -> dict[str, Any] | None:
        """Read-only fallback for pre-cached demo records when local model weights are absent."""
        lang = validate_language(language)
        if not self.cache_dir.is_dir():
            return None
        matches = sorted(
            self.cache_dir.glob(f"{int(track_id):06d}_{lang}_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in matches:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(record, dict) and record.get("mode", "synthesized") == expected_mode:
                return record
        return None

    def put(self, track_id: int, language: str, cache_key: str, record: dict[str, Any]) -> Path:
        lang = validate_language(language)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._entry_path(track_id, lang, cache_key)
        tmp_path = self.cache_dir / f".{target.name}.{threading.get_ident()}.tmp"
        tmp_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp_path.replace(target)
        with self._mem_lock:
            self._mem_cache[(int(track_id), lang, cache_key)] = record
        return target


class OnDemandLyricsGenerator:
    """Single-flight offline acoustic lyric generator backed by deterministic disk cache."""

    def __init__(
        self,
        model_path: Path,
        llama_cli_path: Path,
        cache_dir: Path,
        songdna_settings_hash: str | None = None,
        decoding: DecodingSettings | None = None,
        timeout_seconds: float = 180.0,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        use_arabic_grammar: bool = True,
    ) -> None:
        if int(max_attempts) < 1:
            raise ValueError("max_attempts must be at least 1")
        self.model_path = Path(model_path).resolve()
        self.llama_cli_path = Path(llama_cli_path).resolve()
        self.cache = LyricsDiskCache(cache_dir)
        self.songdna_settings_hash = (
            songdna_settings_hash or ExtractionSettings().settings_hash()
        )
        self.decoding = decoding or DecodingSettings()
        self.timeout_seconds = float(timeout_seconds)
        self.max_attempts = int(max_attempts)
        self.use_arabic_grammar = bool(use_arabic_grammar)
        self.receipt = load_receipt_metadata(self.model_path)
        self._lock = threading.Lock()
        server_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        sibling_server = self.llama_cli_path.with_name(server_name)
        gpu_server = Path(__file__).resolve().parent.parent / "bin_gpu" / server_name
        chosen_server = gpu_server if (sibling_server.is_file() and gpu_server.is_file()) else sibling_server
        self._persistent_server: _PersistentLlamaServer | None = (
            _PersistentLlamaServer(chosen_server, self.model_path, threads=max(8, self.decoding.threads))
            if chosen_server.is_file() and self.model_path.is_file()
            else None
        )

    @property
    def is_ready(self) -> bool:
        return self.model_path.is_file() and self.llama_cli_path.is_file()

    @property
    def is_busy(self) -> bool:
        return self._lock.locked()

    def warmup_async(self) -> None:
        """Pre-load the persistent GPU llama-server in the background on startup."""
        if self._persistent_server is None:
            return

        def _warm() -> None:
            try:
                assert self._persistent_server is not None
                self._persistent_server.ensure_running()
            except (RuntimeError, OSError):
                pass

        threading.Thread(target=_warm, name="tarb-llm-warmup", daemon=True).start()

    def close(self) -> None:
        """Stop the persistent llama-server subprocess cleanly on shutdown."""
        if self._persistent_server is not None:
            self._persistent_server.stop()

    def _grammar_for_language(self, language: str) -> str | None:
        if validate_language(language) == "ar" and self.use_arabic_grammar:
            return ARABIC_LYRICS_GBNF
        return None

    def cache_key_for(self, track_id: int, language: str) -> str:
        lang = validate_language(language)
        return compute_lyrics_cache_key(
            track_id=track_id,
            language=lang,
            model_sha256=self.receipt["model_sha256"],
            songdna_settings_hash=self.songdna_settings_hash,
            decoding_settings_hash=self.decoding.settings_hash(),
            prompt_version=PROMPT_VERSION,
            grammar_used=self._grammar_for_language(lang) is not None,
        )

    def get_cached(self, track_id: int, language: str) -> dict[str, Any] | None:
        lang = validate_language(language)
        key = self.cache_key_for(track_id, lang)
        exact = self.cache.get(track_id, lang, key)
        if exact is not None or self.is_ready:
            return exact
        return self.cache.get_latest_by_mode(track_id, lang, "synthesized")

    def _require_runtime_files(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Offline model file not found: {self.model_path}")
        if not self.llama_cli_path.is_file():
            raise FileNotFoundError(f"Offline runtime not found: {self.llama_cli_path}")

    def _invoke_model(
        self,
        system_prompt: str,
        user_prompt: str,
        track_seed: int,
        grammar: str | None = None,
        decoding: DecodingSettings | None = None,
    ) -> str:
        active_decoding = decoding or self.decoding
        if self._persistent_server is not None:
            try:
                return self._persistent_server.chat_complete(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    decoding=active_decoding,
                    track_seed=track_seed,
                    timeout_seconds=self.timeout_seconds,
                    grammar=grammar,
                )
            except (urllib.error.URLError, OSError, RuntimeError, TimeoutError) as exc:
                logger.warning("Persistent llama-server failed, falling back to llama-cli: %s", exc)
        return _run_llama_cli_once(
            llama_cli_path=self.llama_cli_path,
            model_path=self.model_path,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            decoding=active_decoding,
            track_seed=track_seed,
            timeout_seconds=self.timeout_seconds,
            grammar=grammar,
        )

    def translation_cache_key_for(
        self, track_id: int, target_lang: str, source_text: str
    ) -> str:
        lang = validate_language(target_lang)
        payload = json.dumps(
            {
                "track_id": int(track_id),
                "target_lang": lang,
                "prompt_version": TRANSLATION_PROMPT_VERSION,
                "model_sha256": self.receipt["model_sha256"],
                "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_cached_translation(
        self, track_id: int, target_lang: str, probe: dict[str, Any]
    ) -> dict[str, Any] | None:
        source_text = str(probe.get("lyrics_text") or "").strip()
        if not source_text:
            return None
        lang = validate_language(target_lang)
        key = self.translation_cache_key_for(track_id, lang, source_text)
        exact = self.cache.get(track_id, lang, key)
        if exact is not None or self.is_ready:
            return exact
        return self.cache.get_latest_by_mode(track_id, lang, "translated")

    def _build_translated_record(
        self,
        *,
        track_id: int | None,
        probe: dict[str, Any],
        target_lang: str,
        cache_key: str,
        seed_id: int,
    ) -> dict[str, Any]:
        source_lines = list(probe.get("synced_lines") or [])
        if not source_lines:
            raw_lines = [ln.strip() for ln in str(probe.get("lyrics_text") or "").splitlines() if ln.strip()]
            source_lines = [{"start_s": float(i * 3), "end_s": float((i + 1) * 3), "text": t} for i, t in enumerate(raw_lines)]
        system_prompt, user_prompt = build_translation_prompts(source_lines, target_lang)
        t0 = time.perf_counter()
        tr_decoding = replace(
            self.decoding,
            temperature=0.35,
            max_new_tokens=min(768, max(256, len(source_lines) * 48)),
        )
        translation_grammar = (
            ARABIC_TRANSLATION_GBNF
            if target_lang == "ar" and self.use_arabic_grammar
            else None
        )
        seed = _effective_seed_for_request(self.decoding.seed, seed_id, target_lang, attempt_index=0)
        if type(self)._invoke_model is OnDemandLyricsGenerator._invoke_model:
            raw_out = self._invoke_model(
                system_prompt,
                user_prompt,
                seed,
                grammar=translation_grammar,
                decoding=tr_decoding,
            )
        else:
            raw_out = self._invoke_model(
                system_prompt,
                user_prompt,
                seed,
                grammar=translation_grammar,
            )
        elapsed = round(float(time.perf_counter() - t0), 4)
        synced = align_translated_synced_lines(raw_out, source_lines)
        if not synced:
            raise LyricsValidationError(
                "Offline lyric translation returned empty output.",
                attempts=1,
                attempt_seeds=[seed_id],
                rejection_reasons=[{"attempt": 1, "reasons": ["empty_translation"]}],
            )
        return {
            "mode": "translated",
            "schema_version": SCHEMA_VERSION,
            "prompt_version": TRANSLATION_PROMPT_VERSION,
            "cache_key": cache_key,
            "track_id": track_id,
            "language": target_lang,
            "source_language": str(probe.get("detected_language") or ""),
            "model_id": self.receipt["model_id"],
            "lyrics_text": "\n".join(item["text"] for item in synced),
            "synced_lines": synced,
            "latency_seconds": elapsed,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def translate_synced_lyrics(
        self,
        *,
        track_id: int,
        probe: dict[str, Any],
        target_lang: str,
        regenerate: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Translate real Whisper-transcribed lyrics into target_lang preserving live timestamps."""
        tid = int(track_id)
        lang = validate_language(target_lang)
        source_text = str(probe.get("lyrics_text") or "").strip()
        cache_key = self.translation_cache_key_for(tid, lang, source_text)

        if not regenerate:
            existing = self.cache.get(tid, lang, cache_key)
            if existing is not None:
                return existing, True

        self._require_runtime_files()

        if not self._lock.acquire(blocking=False):
            raise GenerationBusyError(
                "Another offline lyric generation is currently running. Please wait a moment and retry."
            )
        try:
            if not regenerate:
                existing = self.cache.get(tid, lang, cache_key)
                if existing is not None:
                    return existing, True
            record = self._build_translated_record(
                track_id=tid,
                probe=probe,
                target_lang=lang,
                cache_key=cache_key,
                seed_id=tid,
            )
            self.cache.put(tid, lang, cache_key, record)
            return record, False
        finally:
            self._lock.release()

    def translate_synced_ephemeral(
        self,
        *,
        sha256: str,
        probe: dict[str, Any],
        target_lang: str,
    ) -> dict[str, Any]:
        """Translate transcribed lyrics for an in-memory uploaded clip with zero disk persistence."""
        lang = validate_language(target_lang)
        self._require_runtime_files()

        if not self._lock.acquire(blocking=False):
            raise GenerationBusyError(
                "Another offline lyric generation is currently running. Please wait a moment and retry."
            )
        try:
            seed_id = int(sha256[:8], 16) & 0x7FFFFFFF
            return self._build_translated_record(
                track_id=None,
                probe=probe,
                target_lang=lang,
                cache_key=f"ephemeral_tr_{sha256[:16]}_{lang}",
                seed_id=seed_id,
            )
        finally:
            self._lock.release()

    def _synthesize_validated_record(
        self,
        seed_id: int,
        conditioning: dict[str, float],
        lang: str,
        cache_key: str,
        track_id: int | None,
    ) -> dict[str, Any]:
        system_prompt = build_v3_system_prompt(lang)
        user_prompt = build_v3_acoustic_user_prompt(conditioning, lang)
        grammar = self._grammar_for_language(lang)

        attempt_seeds: list[int] = []
        rejection_reasons: list[dict[str, Any]] = []
        accepted_text: str | None = None
        accepted_seed: int | None = None
        accepted_attempt_latency = 0.0

        t_total_start = time.perf_counter()
        for attempt_idx in range(self.max_attempts):
            attempt_seed = _effective_seed_for_request(
                self.decoding.seed, seed_id, lang, attempt_index=attempt_idx
            )
            attempt_seeds.append(attempt_seed)

            t_attempt = time.perf_counter()
            candidate_text = self._invoke_model(
                system_prompt, user_prompt, attempt_seed, grammar=grammar
            )
            attempt_elapsed = float(time.perf_counter() - t_attempt)

            reasons = validate_generated_lyrics(candidate_text, lang)
            if not reasons:
                accepted_text = candidate_text
                accepted_seed = attempt_seed
                accepted_attempt_latency = attempt_elapsed
                break

            rejection_reasons.append(
                {
                    "attempt": attempt_idx + 1,
                    "seed": attempt_seed,
                    "reasons": reasons,
                }
            )

        total_latency = float(time.perf_counter() - t_total_start)
        if accepted_text is None or accepted_seed is None:
            last_reasons = (
                "; ".join(rejection_reasons[-1]["reasons"])
                if rejection_reasons
                else "unknown_validation_failure"
            )
            raise LyricsValidationError(
                f"Generated {lang.upper()} lyrics failed quality validation after "
                f"{self.max_attempts} attempts ({last_reasons}).",
                attempts=self.max_attempts,
                attempt_seeds=attempt_seeds,
                rejection_reasons=rejection_reasons,
            )

        return {
            "mode": "synthesized",
            "cache_key": cache_key,
            "track_id": track_id,
            "language": lang,
            "prompt_version": PROMPT_VERSION,
            "grammar_used": grammar is not None,
            "songdna_settings_hash": self.songdna_settings_hash,
            "decoding_settings_hash": self.decoding.settings_hash(),
            "model_path": self.model_path.name,
            "model_id": self.receipt["model_id"],
            "model_revision": self.receipt["model_revision"],
            "model_sha256": self.receipt["model_sha256"],
            "runtime": self.receipt["runtime"],
            "decoding_settings": {**asdict(self.decoding), "effective_seed": accepted_seed},
            "conditioning": dict(conditioning),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "lyrics_text": accepted_text,
            "validation_passed": True,
            "attempts_count": len(attempt_seeds),
            "attempt_seeds": attempt_seeds,
            "accepted_seed": accepted_seed,
            "rejection_reasons": rejection_reasons,
            "latency_seconds": round(total_latency, 4),
            "accepted_attempt_latency_seconds": round(accepted_attempt_latency, 4),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def generate(
        self,
        track_id: int,
        conditioning: dict[str, float],
        language: str = "en",
        regenerate: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Return `(record, cached)` after validation; retry up to `max_attempts` on failure."""
        tid = int(track_id)
        lang = validate_language(language)
        cache_key = self.cache_key_for(tid, lang)

        if not regenerate:
            existing = self.cache.get(tid, lang, cache_key)
            if existing is not None:
                return existing, True

        self._require_runtime_files()

        if not self._lock.acquire(blocking=False):
            raise GenerationBusyError(
                "Another offline lyric generation is currently running. Please wait a moment and retry."
            )
        try:
            if not regenerate:
                existing = self.cache.get(tid, lang, cache_key)
                if existing is not None:
                    return existing, True
            record = self._synthesize_validated_record(
                seed_id=tid,
                conditioning=conditioning,
                lang=lang,
                cache_key=cache_key,
                track_id=tid,
            )
            self.cache.put(tid, lang, cache_key, record)
            return record, False
        finally:
            self._lock.release()

    def generate_ephemeral(
        self,
        sha256: str,
        conditioning: dict[str, float],
        language: str = "en",
    ) -> dict[str, Any]:
        """Synthesize validated lyrics for an in-memory uploaded clip with zero disk persistence."""
        lang = validate_language(language)
        self._require_runtime_files()

        if not self._lock.acquire(blocking=False):
            raise GenerationBusyError(
                "Another offline lyric generation is currently running. Please wait a moment and retry."
            )
        try:
            seed_id = int(sha256[:8], 16) & 0x7FFFFFFF
            return self._synthesize_validated_record(
                seed_id=seed_id,
                conditioning=conditioning,
                lang=lang,
                cache_key=f"ephemeral_{sha256[:16]}_{lang}",
                track_id=None,
            )
        finally:
            self._lock.release()


def generate_lyrics_batch(
    catalog_features_csv: Path,
    track_ids: Sequence[int],
    model_path: Path,
    llama_cli_path: Path,
    output_dir: Path,
    decoding: DecodingSettings | None = None,
    include_unconditioned_ab: bool = True,
) -> dict[str, Any]:
    """Legacy Milestone 5 batch Arabic conditioned/unconditioned A/B generation."""
    cfg = decoding or DecodingSettings()
    resolved_model = Path(model_path).resolve()
    resolved_cli = Path(llama_cli_path).resolve()
    meta = load_receipt_metadata(resolved_model)

    features_df = pd.read_csv(catalog_features_csv).set_index("track_id")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generations: list[dict[str, Any]] = []
    ab_pairs_blinded: list[dict[str, Any]] = []
    ab_answer_key: list[dict[str, Any]] = []
    rng = np.random.default_rng(cfg.seed)

    for idx, raw_tid in enumerate(track_ids):
        tid = int(raw_tid)
        if tid not in features_df.index:
            raise KeyError(f"Track ID {tid} not found in {catalog_features_csv}")
        row = features_df.loc[tid]
        conditioning = extract_conditioning_values(row)
        cond_prompt = build_conditioned_user_prompt(conditioning)
        cond_seed = int(cfg.seed + idx * 17 + 1)
        cond_text = _run_llama_cli_once(
            resolved_cli,
            resolved_model,
            _LEGACY_M5_SYSTEM_PROMPT,
            cond_prompt,
            cfg,
            track_seed=cond_seed,
        )

        generations.append(
            {
                "track_id": tid,
                "genre": str(row["genre"]),
                "mode": "conditioned",
                "prompt_version": LEGACY_M5_PROMPT_VERSION,
                "conditioning": conditioning,
                "model_id": meta["model_id"],
                "model_revision": meta["model_revision"],
                "model_filename": meta["model_filename"],
                "model_sha256": meta["model_sha256"],
                "runtime": meta["runtime"],
                "decoding_settings": {**asdict(cfg), "effective_seed": cond_seed},
                "system_prompt": _LEGACY_M5_SYSTEM_PROMPT,
                "user_prompt": cond_prompt,
                "lyrics_text": cond_text,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

        if include_unconditioned_ab:
            uncond_prompt = build_unconditioned_user_prompt()
            uncond_seed = int(cfg.seed + idx * 17 + 2)
            uncond_text = _run_llama_cli_once(
                resolved_cli,
                resolved_model,
                _LEGACY_M5_SYSTEM_PROMPT,
                uncond_prompt,
                cfg,
                track_seed=uncond_seed,
            )
            generations.append(
                {
                    "track_id": tid,
                    "genre": str(row["genre"]),
                    "mode": "unconditioned",
                    "prompt_version": LEGACY_M5_PROMPT_VERSION,
                    "conditioning": None,
                    "model_id": meta["model_id"],
                    "model_revision": meta["model_revision"],
                    "model_filename": meta["model_filename"],
                    "model_sha256": meta["model_sha256"],
                    "runtime": meta["runtime"],
                    "decoding_settings": {**asdict(cfg), "effective_seed": uncond_seed},
                    "system_prompt": _LEGACY_M5_SYSTEM_PROMPT,
                    "user_prompt": uncond_prompt,
                    "lyrics_text": uncond_text,
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )

            cond_is_a = bool(rng.integers(0, 2) == 0)
            ab_pairs_blinded.append(
                {
                    "pair_id": f"pair_{idx + 1:02d}",
                    "track_id": tid,
                    "genre": str(row["genre"]),
                    "option_A": cond_text if cond_is_a else uncond_text,
                    "option_B": uncond_text if cond_is_a else cond_text,
                    "rating_prompt": (
                        "Listen to the 30-second audio track, then choose which Arabic lyric draft "
                        "(Option A or Option B) better matches its tempo, energy, and mood."
                    ),
                }
            )
            ab_answer_key.append(
                {
                    "pair_id": f"pair_{idx + 1:02d}",
                    "track_id": tid,
                    "conditioned_option": "A" if cond_is_a else "B",
                    "unconditioned_option": "B" if cond_is_a else "A",
                }
            )

    lyrics_path = out_dir / "generated_lyrics.json"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": LEGACY_M5_PROMPT_VERSION,
        "model_id": meta["model_id"],
        "model_revision": meta["model_revision"],
        "model_filename": meta["model_filename"],
        "model_sha256": meta["model_sha256"],
        "runtime": meta["runtime"],
        "offline_flag_enforced": True,
        "corpus_text_used_in_prompt": False,
        "decoding_settings": asdict(cfg),
        "track_ids": [int(t) for t in track_ids],
        "generations": generations,
    }
    lyrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    artifacts = {"generated_lyrics_json": str(lyrics_path)}
    if include_unconditioned_ab:
        blinded_path = out_dir / "blinded_ab_study.json"
        key_path = out_dir / "blinded_ab_key.json"
        blinded_path.write_text(
            json.dumps(
                {
                    "study_protocol": (
                        "Blinded A/B comparison of SongDNA-conditioned vs unconditioned Arabic "
                        "generations for identical tracks using identical model, language, and decoding settings."
                    ),
                    "prompt_version": LEGACY_M5_PROMPT_VERSION,
                    "model_id": meta["model_id"],
                    "model_revision": meta["model_revision"],
                    "model_sha256": meta["model_sha256"],
                    "human_judgments_collected": False,
                    "pairs": ab_pairs_blinded,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        key_path.write_text(
            json.dumps({"answer_key": ab_answer_key}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        artifacts["blinded_ab_study_json"] = str(blinded_path)
        artifacts["blinded_ab_key_json"] = str(key_path)

    return {
        "status": "ok",
        "model_id": meta["model_id"],
        "model_revision": meta["model_revision"],
        "model_sha256": meta["model_sha256"],
        "tracks_count": len(track_ids),
        "total_generations": len(generations),
        "artifacts": artifacts,
    }
