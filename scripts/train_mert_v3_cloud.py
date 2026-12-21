"""Standalone Kaggle T4 GPU training & evaluation script for Tarb v3 (MERT-v1-330M).

Upgraded with MIR best practices for 50%+ Artist-disjoint Precision@10 on FMA-small:
  - Multi-layer feature extraction across all 25 MERT-v1-330M representations
    (CNN projection + 24 transformer layers) with learnable softmax layer-weighted sum.
  - Proper 5-second window chunking (matching MERT pretraining) across 30s clips,
    executed in FP16 with torch.no_grad(), exact global mean+std pooling across frames,
    parallel audio prefetching, and lightweight 500-track shard checkpointing.
  - Genre-balanced, cross-artist-aware Supervised Contrastive (SupCon) + optional
    Cosine Margin (ArcFace-style) metric learning strictly on the official Artist-disjoint
    `training` split, tuned with early stopping on `validation` Precision@10 (seed=42).
  - Strict apples-to-apples evaluation on the official `test` split (both
    exclude_same_artist=True and False), reporting Precision@10 (with 95% query and
    artist-clustered bootstrap CIs), standard MAP@10, and MRR alongside v1/v2 baselines.

Saves ONLY 3 compact outputs to /kaggle/working/:
  - mert_v3_projection.pt
  - fma_mert_v3_embeddings.npz
  - eval_metrics.json
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterator

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure nnAudio is available (imported by MERT-v1-330M custom HF code)
try:
    import nnAudio  # noqa: F401
except ImportError:
    print("[setup] Installing nnAudio for MERT-v1-330M...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nnAudio"])

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

try:
    import torchaudio
except Exception:
    torchaudio = None

SEED = 42
BOOTSTRAP_SEED = 20261231
BOOTSTRAP_RESAMPLES = 10000
MODEL_NAME = "m-a-p/MERT-v1-330M"
SAMPLE_RATE = 24000
MAX_DURATION_S = 30.0
CHUNK_DURATION_S = 5.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_S)
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_S)
CHUNK_BATCH_SIZE = 12  # 12 x 5s chunks (~2 tracks) per GPU FP16 forward pass
PREFETCH_TRACKS = 32
CHECKPOINT_EVERY = 500
HIDDEN_DIM = 512
PROJ_DIM = 256

# 8 known corrupt/silent tracks in FMA-small (matching tarb/data/catalog/rejected_tracks.json)
KNOWN_REJECTED_TRACK_IDS = frozenset({72059, 98565, 98567, 98569, 99134, 107535, 108925, 133297})


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_fma_paths() -> tuple[Path, Path]:
    """Locate tracks.csv and fma_small audio root under /kaggle/input or DATA_DIR."""
    search_roots: list[Path] = []
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        search_roots.append(Path(env_dir))
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        search_roots.append(kaggle_input)
    local_fallback = Path("data/fma")
    if local_fallback.exists():
        search_roots.append(local_fallback)

    tracks_csv: Path | None = None
    audio_dir: Path | None = None

    for root in search_roots:
        if tracks_csv is None:
            for cand in root.rglob("tracks.csv"):
                tracks_csv = cand
                break
        if audio_dir is None:
            for cand in root.rglob("000002.mp3"):
                audio_dir = cand.parent.parent
                break
        if tracks_csv is not None and audio_dir is not None:
            break

    if tracks_csv is None or audio_dir is None:
        raise FileNotFoundError(
            f"Could not locate FMA tracks.csv and audio_dir under {search_roots}. "
            "Set DATA_DIR or mount aaronyim/fma-small in /kaggle/input/."
        )
    print(f"[data] tracks.csv = {tracks_csv}", flush=True)
    print(f"[data] audio_dir  = {audio_dir}", flush=True)
    return tracks_csv, audio_dir


def load_fma_small_metadata(tracks_csv: Path) -> pd.DataFrame:
    """Load FMA-small metadata and assert strict Artist-disjoint splits."""
    raw = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    small = raw[(raw[("set", "subset")] == "small") & raw[("track", "genre_top")].notna()].copy()
    small.index = small.index.astype(int)

    df = pd.DataFrame(
        {
            "track_id": small.index.astype(int),
            "genre": small[("track", "genre_top")].astype(str),
            "artist_id": pd.to_numeric(small[("artist", "id")], errors="coerce").astype(int),
            "split": small[("set", "split")].astype(str),
        }
    ).sort_values("track_id").reset_index(drop=True)

    df = df[~df["track_id"].isin(KNOWN_REJECTED_TRACK_IDS)].reset_index(drop=True)

    splits = ("training", "validation", "test")
    artists_by_split = {
        s: set(df.loc[df["split"] == s, "artist_id"].tolist()) for s in splits
    }
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = artists_by_split[a] & artists_by_split[b]
            if overlap:
                raise ValueError(f"Artist leakage between {a} and {b}: {len(overlap)} artists")

    print(
        f"[data] Loaded {len(df)} FMA-small tracks "
        f"(train={len(df[df['split'] == 'training'])}, "
        f"val={len(df[df['split'] == 'validation'])}, "
        f"test={len(df[df['split'] == 'test'])})",
        flush=True,
    )
    return df


def audio_path_for_track(track_id: int, audio_dir: Path) -> Path:
    tid_str = f"{int(track_id):06d}"
    return audio_dir / tid_str[:3] / f"{tid_str}.mp3"


def load_audio_24k(path: Path) -> np.ndarray | None:
    """Decode up to 30s of mono 24 kHz audio; return None if corrupt or silent."""
    y: np.ndarray | None = None
    try:
        with sf.SoundFile(str(path)) as f:
            sr = int(f.samplerate)
            frames = int(sr * MAX_DURATION_S)
            data = f.read(frames=frames, dtype="float32", always_2d=True)
        if data.size > 0:
            mono = data.mean(axis=1)
            if sr != SAMPLE_RATE:
                if torchaudio is not None:
                    mono = torchaudio.functional.resample(
                        torch.from_numpy(mono), orig_freq=sr, new_freq=SAMPLE_RATE
                    ).numpy()
                else:
                    mono = librosa.resample(mono, orig_sr=sr, target_sr=SAMPLE_RATE)
            y = mono
    except Exception:
        y = None

    if y is None:
        try:
            y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True, duration=MAX_DURATION_S)
        except Exception:
            return None

    if y is None or len(y) < SAMPLE_RATE or not np.all(np.isfinite(y)):
        return None
    rms = float(np.sqrt(np.mean(y**2)))
    if rms < 1e-5:
        return None
    if len(y) > MAX_SAMPLES:
        y = y[:MAX_SAMPLES]
    return y.astype(np.float32)


def slice_into_5s_chunks(wave: np.ndarray) -> list[np.ndarray]:
    """Slice a <=30s waveform into clean 5-second windows matching MERT pretraining."""
    n = len(wave)
    if n <= CHUNK_SAMPLES:
        padded = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        padded[:n] = wave
        return [padded]

    chunks: list[np.ndarray] = []
    start = 0
    while start + CHUNK_SAMPLES <= n:
        chunks.append(wave[start : start + CHUNK_SAMPLES])
        start += CHUNK_SAMPLES

    rem = n - start
    # If remaining tail is >= 1.5s, take a clean trailing 5s window (avoids zero-padding)
    if rem >= int(1.5 * SAMPLE_RATE):
        chunks.append(wave[n - CHUNK_SAMPLES : n])
    return chunks


def extract_multilayer_mert_embeddings(
    df: pd.DataFrame,
    audio_dir: Path,
    work_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract all-layer mean+std pooled FP16 MERT-v1-330M embeddings using 5s chunks.

    Returns:
      valid_ids: (N,) int64
      layer_embeddings: (N, num_layers, 2 * hidden_dim) float16
      stats: extraction timing/count metadata
    """
    shard_dir = work_dir / "mert_ckpt_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    done_map: dict[int, np.ndarray] = {}
    existing_shards = sorted(shard_dir.glob("shard_*.npz"))
    for sp in existing_shards:
        loaded = np.load(sp)
        for tid, mat in zip(loaded["track_ids"].tolist(), loaded["embeddings"], strict=True):
            done_map[int(tid)] = mat
    if done_map:
        print(f"[mert] Resumed {len(done_map)} tracks from {len(existing_shards)} shard(s)", flush=True)

    todo_ids = [int(t) for t in df["track_id"].tolist() if int(t) not in done_map]
    print(
        f"[mert] Extracting {len(todo_ids)} tracks on {device} "
        f"(5s chunks, all layers, FP16, chunk_batch={CHUNK_BATCH_SIZE})...",
        flush=True,
    )

    t0 = time.time()
    skipped_ids: list[int] = []

    if todo_ids:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, trust_remote_code=True)
        config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if not hasattr(config, "conv_pos_batch_norm"):
            config.conv_pos_batch_norm = False
        model = AutoModel.from_pretrained(MODEL_NAME, config=config, trust_remote_code=True).to(device)
        model.eval()

        pending_shard_ids: list[int] = []
        pending_shard_mats: list[np.ndarray] = []
        shard_idx = len(existing_shards)

        def save_shard() -> None:
            nonlocal shard_idx
            if not pending_shard_ids:
                return
            shard_path = shard_dir / f"shard_{shard_idx:04d}.npz"
            np.savez(
                shard_path,
                track_ids=np.array(pending_shard_ids, dtype=np.int64),
                embeddings=np.stack(pending_shard_mats, axis=0).astype(np.float16),
            )
            shard_idx += 1
            pending_shard_ids.clear()
            pending_shard_mats.clear()
            elapsed = time.time() - t0
            print(
                f"[mert] Checkpoint saved ({shard_path.name}): "
                f"{len(done_map)}/{len(df)} tracks ({elapsed:.1f}s)",
                flush=True,
            )

        def decode_one(tid: int) -> tuple[int, list[np.ndarray] | None]:
            wave = load_audio_24k(audio_path_for_track(tid, audio_dir))
            if wave is None:
                return tid, None
            return tid, slice_into_5s_chunks(wave)

        def run_chunk_batch(chunk_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Run a batch of 5s chunks through MERT; return per-chunk (sum, sum_sq, frame_count)."""
            inputs = processor(
                chunk_list,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs["input_values"].to(device, non_blocking=True)
            with torch.no_grad(), torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda"), dtype=torch.float16
            ):
                outputs = model(input_values=input_values, output_hidden_states=True)
                # Stack all layers -> (L, B, T, D)
                hs = torch.stack(outputs.hidden_states, dim=0).float()
                # Exact sufficient statistics per chunk in float64 for numerical stability
                chunk_sum = hs.sum(dim=2).permute(1, 0, 2).double().cpu().numpy()      # (B, L, D)
                chunk_sumsq = (hs * hs).sum(dim=2).permute(1, 0, 2).double().cpu().numpy()  # (B, L, D)
                t_frames = np.full(hs.shape[1], hs.shape[2], dtype=np.int64)
            return chunk_sum, chunk_sumsq, t_frames

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(todo_ids), PREFETCH_TRACKS):
                batch_tids = todo_ids[start : start + PREFETCH_TRACKS]
                decoded = list(pool.map(decode_one, batch_tids))

                # Flatten chunks across this prefetch group while tracking ownership
                flat_chunks: list[np.ndarray] = []
                track_slices: list[tuple[int, int, int]] = []  # (tid, c_start, c_end)
                for tid, chunks in decoded:
                    if chunks is None:
                        skipped_ids.append(tid)
                        print(f"[mert] Skipping unreadable/silent track {tid}", flush=True)
                        continue
                    c_start = len(flat_chunks)
                    flat_chunks.extend(chunks)
                    track_slices.append((tid, c_start, len(flat_chunks)))

                if not flat_chunks:
                    continue

                # Run GPU forward passes in micro-batches of CHUNK_BATCH_SIZE
                sums_list: list[np.ndarray] = []
                sumsqs_list: list[np.ndarray] = []
                counts_list: list[np.ndarray] = []
                for c0 in range(0, len(flat_chunks), CHUNK_BATCH_SIZE):
                    s, sq, cnt = run_chunk_batch(flat_chunks[c0 : c0 + CHUNK_BATCH_SIZE])
                    sums_list.append(s)
                    sumsqs_list.append(sq)
                    counts_list.append(cnt)

                all_sums = np.concatenate(sums_list, axis=0)      # (C_total, L, D)
                all_sumsqs = np.concatenate(sumsqs_list, axis=0)  # (C_total, L, D)
                all_counts = np.concatenate(counts_list, axis=0)  # (C_total,)

                # Reassemble exact global mean + std across all frames of all chunks per track
                for tid, c_start, c_end in track_slices:
                    total_t = float(all_counts[c_start:c_end].sum())
                    mean_ld = all_sums[c_start:c_end].sum(axis=0) / total_t
                    var_ld = np.maximum(
                        (all_sumsqs[c_start:c_end].sum(axis=0) / total_t) - (mean_ld * mean_ld),
                        0.0,
                    )
                    std_ld = np.sqrt(var_ld)
                    feat_l2d = np.concatenate([mean_ld, std_ld], axis=-1).astype(np.float16)
                    done_map[tid] = feat_l2d
                    pending_shard_ids.append(tid)
                    pending_shard_mats.append(feat_l2d)

                if len(pending_shard_ids) >= CHECKPOINT_EVERY:
                    save_shard()

        save_shard()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed_total = time.time() - t0
    valid_ids = np.array([int(t) for t in df["track_id"].tolist() if int(t) in done_map], dtype=np.int64)
    layer_embeddings = np.stack([done_map[int(t)] for t in valid_ids], axis=0).astype(np.float16)
    print(
        f"[mert] Ready: {len(valid_ids)} tracks, shape={layer_embeddings.shape}, "
        f"elapsed={elapsed_total:.1f}s",
        flush=True,
    )
    stats = {
        "extracted_tracks": int(len(valid_ids)),
        "skipped_tracks": skipped_ids,
        "num_layers": int(layer_embeddings.shape[1]),
        "per_layer_embed_dim": int(layer_embeddings.shape[2]),
        "chunk_duration_s": CHUNK_DURATION_S,
        "max_duration_s": MAX_DURATION_S,
        "extraction_elapsed_s": float(elapsed_total),
    }
    return valid_ids, layer_embeddings, stats


class LayerWeightedMERTProjectionHead(nn.Module):
    """Learnable multi-layer weighted aggregation + L2-normalized MLP projection head."""

    def __init__(
        self,
        num_layers: int,
        embed_dim: int,
        hidden_dim: int = HIDDEN_DIM,
        proj_dim: int = PROJ_DIM,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim
        self.dropout = dropout

        # Learnable softmax weights across all MERT layers (initialized slightly toward upper-mid layers)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.in_norm = nn.LayerNorm(embed_dim)
        self.in_drop = nn.Dropout(dropout)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

    def aggregate_layers(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate (B, L, D) -> (B, D) with per-layer LayerNorm and learnable softmax weights."""
        # Standardize each layer's feature vector independently so activation scales match
        x_norm = F.layer_norm(x, (self.embed_dim,))
        weights = F.softmax(self.layer_weights, dim=0)  # (L,)
        return torch.einsum("l,bld->bd", weights, x_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = self.aggregate_layers(x)
        x = self.in_drop(self.in_norm(x))
        return F.normalize(self.net(x), p=2, dim=-1)


class CosineMarginClassifier(nn.Module):
    """Auxiliary ArcFace / Cosine Margin classifier used ONLY during training."""

    def __init__(self, proj_dim: int, num_classes: int, scale: float = 16.0, margin: float = 0.25) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        cosine = torch.matmul(embeddings, w.T).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        one_hot = F.one_hot(labels, num_classes=w.shape[0]).float()
        # CosFace additive cosine margin (numerically smooth & stable)
        logits = self.scale * (cosine - one_hot * self.margin)
        return F.cross_entropy(logits, labels, label_smoothing=0.05)


def cross_artist_supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    artist_ids: torch.Tensor,
    temperature: float = 0.10,
) -> torch.Tensor:
    """Supervised Contrastive Loss focused on cross-artist same-genre positive pairs.

    Same-artist pairs are masked out of both positives and negatives so the model
    explicitly optimizes unseen-artist retrieval (matching the test protocol).
    """
    device = features.device
    b = features.shape[0]
    labels_col = labels.contiguous().view(-1, 1)
    artists_col = artist_ids.contiguous().view(-1, 1)

    same_genre = torch.eq(labels_col, labels_col.T)
    same_artist = torch.eq(artists_col, artists_col.T)
    eye = torch.eye(b, dtype=torch.bool, device=device)

    # Valid contrast pairs exclude self and same-artist tracks
    valid_denom = ~(eye | same_artist)
    pos_mask = (same_genre & valid_denom).float()
    denom_mask = valid_denom.float()

    logits = torch.matmul(features, features.T) / temperature
    # Mask invalid entries before row-max for stability
    masked_logits = logits.masked_fill(~valid_denom, -1e4)
    logits_max, _ = torch.max(masked_logits, dim=1, keepdim=True)
    logits = logits - logits_max.detach()

    exp_logits = torch.exp(logits) * denom_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

    pos_per_row = pos_mask.sum(1)
    valid_rows = pos_per_row > 0
    if not valid_rows.any():
        return torch.tensor(0.0, device=device, requires_grad=True)
    mean_log_prob_pos = (pos_mask[valid_rows] * log_prob[valid_rows]).sum(1) / pos_per_row[valid_rows]
    return -mean_log_prob_pos.mean()


class GenreBalancedBatchSampler:
    """Yields genre-balanced batches (P genres x K tracks/genre) prioritizing distinct artists."""

    def __init__(
        self,
        labels: np.ndarray,
        artist_ids: np.ndarray,
        samples_per_genre: int = 32,
        seed: int = SEED,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int64)
        self.artist_ids = np.asarray(artist_ids, dtype=np.int64)
        self.samples_per_genre = samples_per_genre
        self.genres = sorted(set(self.labels.tolist()))
        self.by_genre: dict[int, list[int]] = {
            g: np.where(self.labels == g)[0].tolist() for g in self.genres
        }
        self.min_genre_count = min(len(v) for v in self.by_genre.values())
        self.batches_per_epoch = max(1, self.min_genre_count // samples_per_genre)
        self.epoch = 0
        self.seed = seed

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        self.epoch += 1

        # Shuffle each genre's indices with artist-spread ordering so batches have diverse artists
        permuted: dict[int, list[int]] = {}
        for g in self.genres:
            idxs = self.by_genre[g].copy()
            rng.shuffle(idxs)
            # Interleave by artist_id so consecutive slices maximize distinct artists
            by_artist: dict[int, list[int]] = {}
            for idx in idxs:
                by_artist.setdefault(int(self.artist_ids[idx]), []).append(idx)
            artist_keys = list(by_artist.keys())
            rng.shuffle(artist_keys)
            interleaved: list[int] = []
            while artist_keys:
                next_keys = []
                for ak in artist_keys:
                    interleaved.append(by_artist[ak].pop())
                    if by_artist[ak]:
                        next_keys.append(ak)
                artist_keys = next_keys
            permuted[g] = interleaved

        for b in range(self.batches_per_epoch):
            batch: list[int] = []
            s = b * self.samples_per_genre
            e = s + self.samples_per_genre
            for g in self.genres:
                batch.extend(permuted[g][s:e])
            rng.shuffle(batch)
            yield batch


def bootstrap_mean_ci(
    values: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(resamples, n))
    boot_means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n": int(n),
    }


def artist_clustered_bootstrap_mean_ci(
    values: np.ndarray,
    artist_ids: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    groups: dict[int, list[float]] = {}
    for val, artist in zip(arr.tolist(), artist_ids.tolist(), strict=True):
        groups.setdefault(int(artist), []).append(float(val))
    artist_keys = sorted(groups.keys())
    sums = np.array([sum(groups[a]) for a in artist_keys], dtype=np.float64)
    counts = np.array([len(groups[a]) for a in artist_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = len(artist_keys)
    idx = rng.integers(0, m, size=(resamples, m))
    boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n_queries": int(len(arr)),
        "n_artists": int(m),
    }


def evaluate_retrieval(
    pool_vecs: np.ndarray,
    pool_ids: np.ndarray,
    pool_genres: list[str],
    pool_artists: np.ndarray,
    query_vecs: np.ndarray,
    query_ids: np.ndarray,
    query_genres: list[str],
    query_artists: np.ndarray,
    k: int = 10,
    exclude_same_artist: bool = True,
    with_ci: bool = False,
) -> dict[str, Any]:
    """Compute apples-to-apples Precision@k, standard MAP@k, MRR, and per-genre metrics."""
    p_norm = pool_vecs.astype(np.float64)
    p_norm = p_norm / np.maximum(np.linalg.norm(p_norm, axis=1, keepdims=True), 1e-12)
    q_norm = query_vecs.astype(np.float64)
    q_norm = q_norm / np.maximum(np.linalg.norm(q_norm, axis=1, keepdims=True), 1e-12)

    sim_matrix = q_norm @ p_norm.T  # (Q, P)
    p_at_k = np.zeros(len(query_ids), dtype=np.float64)
    ap_at_k = np.zeros(len(query_ids), dtype=np.float64)
    mrr_scores = np.zeros(len(query_ids), dtype=np.float64)

    pool_genres_arr = np.array(pool_genres)
    ranks = np.arange(1, k + 1, dtype=np.float64)

    for i in range(len(query_ids)):
        sims = sim_matrix[i].copy()
        invalid = pool_ids == query_ids[i]
        if exclude_same_artist:
            invalid = invalid | (pool_artists == query_artists[i])
        sims[invalid] = -np.inf

        eligible_rel_total = int(np.sum((~invalid) & (pool_genres_arr == query_genres[i])))
        denom = float(min(eligible_rel_total, k))

        # Deterministic tie-breaking via stable mergesort (pool is pre-sorted by track_id)
        top_idx = np.argsort(-sims, kind="mergesort")[:k]
        rel = (pool_genres_arr[top_idx] == query_genres[i]).astype(np.float64)

        p_at_k[i] = rel.mean()
        if rel.sum() > 0 and denom > 0:
            cum_hits = np.cumsum(rel)
            ap_at_k[i] = float((cum_hits * rel / ranks).sum() / denom)
            first_hit = int(np.argmax(rel > 0)) + 1
            mrr_scores[i] = 1.0 / float(first_hit)
        else:
            ap_at_k[i] = 0.0
            mrr_scores[i] = 0.0

    q_genres_arr = np.array(query_genres)
    per_genre = {
        g: {
            "precision_at_10": float(p_at_k[q_genres_arr == g].mean()),
            "map_at_10": float(ap_at_k[q_genres_arr == g].mean()),
            "mrr": float(mrr_scores[q_genres_arr == g].mean()),
            "n_queries": int((q_genres_arr == g).sum()),
        }
        for g in sorted(set(query_genres))
    }

    res: dict[str, Any] = {
        "precision_at_10": float(p_at_k.mean()),
        "map_at_10": float(ap_at_k.mean()),
        "mrr": float(mrr_scores.mean()),
        "n_queries": int(len(query_ids)),
        "exclude_same_artist": bool(exclude_same_artist),
        "per_genre": per_genre,
    }
    if with_ci:
        res["query_bootstrap_95ci"] = bootstrap_mean_ci(p_at_k)
        res["artist_clustered_bootstrap_95ci"] = artist_clustered_bootstrap_mean_ci(
            p_at_k, query_artists
        )
    return res


def project_in_batches(
    head: LayerWeightedMERTProjectionHead,
    layer_embeddings: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Run LayerWeightedMERTProjectionHead in memory-safe mini-batches."""
    head.eval()
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(layer_embeddings), batch_size):
            bx = torch.tensor(layer_embeddings[i : i + batch_size], dtype=torch.float32, device=device)
            outs.append(head(bx).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def train_and_tune_projection(
    df: pd.DataFrame,
    layer_embeddings: np.ndarray,
    device: torch.device,
) -> tuple[LayerWeightedMERTProjectionHead, dict[str, Any], list[dict[str, Any]]]:
    """Train strictly on `training`, tune & early-stop strictly on `validation` P@10."""
    num_layers = int(layer_embeddings.shape[1])
    embed_dim = int(layer_embeddings.shape[2])
    genres = sorted(df["genre"].unique().tolist())
    num_classes = len(genres)
    genre_to_idx = {g: i for i, g in enumerate(genres)}
    labels_all = np.array([genre_to_idx[g] for g in df["genre"].tolist()], dtype=np.int64)
    artists_all = df["artist_id"].to_numpy(dtype=np.int64)

    train_mask = (df["split"] == "training").to_numpy()
    val_mask = (df["split"] == "validation").to_numpy()
    dev_mask = train_mask | val_mask

    x_train_np = layer_embeddings[train_mask]  # keep float16 on CPU, move batches to GPU as float32
    y_train_np = labels_all[train_mask]
    a_train_np = artists_all[train_mask]

    x_dev_np = layer_embeddings[dev_mask]
    x_val_np = layer_embeddings[val_mask]
    dev_df = df[dev_mask].reset_index(drop=True)
    val_df = df[val_mask].reset_index(drop=True)

    dev_ids = dev_df["track_id"].to_numpy(dtype=np.int64)
    dev_genres = dev_df["genre"].tolist()
    dev_artists = dev_df["artist_id"].to_numpy(dtype=np.int64)
    val_ids = val_df["track_id"].to_numpy(dtype=np.int64)
    val_genres = val_df["genre"].tolist()
    val_artists = val_df["artist_id"].to_numpy(dtype=np.int64)

    # Focused, high-leverage MIR hyperparameter sweep (tuned strictly on val P@10)
    search_space = [
        {"loss_mode": "supcon", "temperature": 0.08, "cosface_weight": 0.0, "lr": 5e-4, "dropout": 0.35, "weight_decay": 2e-2},
        {"loss_mode": "supcon", "temperature": 0.12, "cosface_weight": 0.0, "lr": 5e-4, "dropout": 0.35, "weight_decay": 2e-2},
        {"loss_mode": "supcon_cosface", "temperature": 0.10, "cosface_weight": 0.5, "lr": 5e-4, "dropout": 0.35, "weight_decay": 2e-2},
        {"loss_mode": "supcon_cosface", "temperature": 0.10, "cosface_weight": 1.0, "lr": 5e-4, "dropout": 0.40, "weight_decay": 3e-2},
        {"loss_mode": "supcon_cosface", "temperature": 0.08, "cosface_weight": 0.5, "lr": 1e-3, "dropout": 0.40, "weight_decay": 3e-2},
        {"loss_mode": "cosface_only", "temperature": 0.10, "cosface_weight": 1.0, "lr": 5e-4, "dropout": 0.35, "weight_decay": 2e-2},
    ]

    best_overall_val = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None
    best_cfg: dict[str, Any] = {}
    sweep_results: list[dict[str, Any]] = []

    max_epochs = 50
    patience = 8  # in eval steps (evaluated every 2 epochs -> 16 epochs patience)

    for cfg_idx, cfg in enumerate(search_space, start=1):
        set_seed(SEED)
        head = LayerWeightedMERTProjectionHead(
            num_layers=num_layers,
            embed_dim=embed_dim,
            hidden_dim=HIDDEN_DIM,
            proj_dim=PROJ_DIM,
            dropout=cfg["dropout"],
        ).to(device)

        aux_cls = CosineMarginClassifier(PROJ_DIM, num_classes, scale=16.0, margin=0.25).to(device)
        params = list(head.parameters()) + (
            list(aux_cls.parameters()) if cfg["cosface_weight"] > 0 else []
        )
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=cfg["lr"] * 0.05
        )
        sampler = GenreBalancedBatchSampler(
            y_train_np, a_train_np, samples_per_genre=32, seed=SEED
        )

        cfg_best_val = -1.0
        cfg_best_epoch = 0
        cfg_best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            head.train()
            aux_cls.train()
            for batch_indices in sampler:
                bx = torch.tensor(x_train_np[batch_indices], dtype=torch.float32, device=device)
                by = torch.tensor(y_train_np[batch_indices], dtype=torch.long, device=device)
                ba = torch.tensor(a_train_np[batch_indices], dtype=torch.long, device=device)

                optimizer.zero_grad()
                z = head(bx)
                loss = torch.tensor(0.0, device=device)
                if cfg["loss_mode"] in ("supcon", "supcon_cosface"):
                    loss = loss + cross_artist_supcon_loss(z, by, ba, temperature=cfg["temperature"])
                if cfg["cosface_weight"] > 0.0:
                    loss = loss + cfg["cosface_weight"] * aux_cls(z, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                optimizer.step()
            scheduler.step()

            if epoch % 2 == 0 or epoch == max_epochs:
                z_dev = project_in_batches(head, x_dev_np, device)
                z_val = project_in_batches(head, x_val_np, device)
                val_res = evaluate_retrieval(
                    pool_vecs=z_dev,
                    pool_ids=dev_ids,
                    pool_genres=dev_genres,
                    pool_artists=dev_artists,
                    query_vecs=z_val,
                    query_ids=val_ids,
                    query_genres=val_genres,
                    query_artists=val_artists,
                    k=10,
                    exclude_same_artist=True,
                    with_ci=False,
                )
                val_p10 = val_res["precision_at_10"]
                if val_p10 > cfg_best_val + 1e-5:
                    cfg_best_val = val_p10
                    cfg_best_epoch = epoch
                    cfg_best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        record = {
            **cfg,
            "best_epoch": cfg_best_epoch,
            "val_precision_at_10": float(cfg_best_val),
        }
        sweep_results.append(record)
        print(
            f"[train] ({cfg_idx}/{len(search_space)}) {cfg['loss_mode']} "
            f"T={cfg['temperature']} cf={cfg['cosface_weight']} lr={cfg['lr']} "
            f"drop={cfg['dropout']} -> val_P@10={cfg_best_val:.4f} (epoch {cfg_best_epoch})",
            flush=True,
        )

        if cfg_best_val > best_overall_val:
            best_overall_val = cfg_best_val
            best_state_dict = cfg_best_state
            best_cfg = record

    assert best_state_dict is not None
    best_head = LayerWeightedMERTProjectionHead(
        num_layers=num_layers,
        embed_dim=embed_dim,
        hidden_dim=HIDDEN_DIM,
        proj_dim=PROJ_DIM,
        dropout=best_cfg["dropout"],
    )
    best_head.load_state_dict(best_state_dict)
    best_head.to(device).eval()
    return best_head, best_cfg, sweep_results


def compute_zeroshot_vectors(layer_embeddings: np.ndarray, layer_indices: list[int]) -> np.ndarray:
    """Compute L2-normalized per-layer-standardized average across selected MERT layers."""
    selected = layer_embeddings[:, layer_indices, :].astype(np.float32)  # (N, K, D)
    mean = selected.mean(axis=-1, keepdims=True)
    std = np.maximum(selected.std(axis=-1, keepdims=True), 1e-6)
    normed = (selected - mean) / std
    avg = normed.mean(axis=1)
    avg = avg / np.maximum(np.linalg.norm(avg, axis=1, keepdims=True), 1e-12)
    return avg.astype(np.float32)


def main() -> None:
    set_seed(SEED)
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("kaggle_working_local")
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} torch={torch.__version__}", flush=True)

    tracks_csv, audio_dir = discover_fma_paths()
    df = load_fma_small_metadata(tracks_csv)

    valid_ids, layer_embeddings, extraction_stats = extract_multilayer_mert_embeddings(
        df, audio_dir, work_dir, device
    )
    df = df[df["track_id"].isin(set(valid_ids.tolist()))].sort_values("track_id").reset_index(drop=True)
    id_to_row = {int(tid): i for i, tid in enumerate(valid_ids.tolist())}
    row_order = [id_to_row[int(t)] for t in df["track_id"].tolist()]
    layer_embeddings = layer_embeddings[row_order]

    num_layers = int(layer_embeddings.shape[1])
    embed_dim = int(layer_embeddings.shape[2])

    # Train & tune projection head strictly on train / val
    head, best_cfg, sweep_results = train_and_tune_projection(df, layer_embeddings, device)
    learned_weights = F.softmax(head.layer_weights.detach().cpu(), dim=0).numpy().tolist()
    top_layers = sorted(enumerate(learned_weights), key=lambda x: -x[1])[:6]
    print(f"[train] Selected config: {best_cfg}", flush=True)
    print(
        "[train] Top learned MERT layers: "
        + ", ".join(f"L{idx}={w:.3f}" for idx, w in top_layers),
        flush=True,
    )

    # Project all catalog tracks
    proj_embeddings = project_in_batches(head, layer_embeddings, device)

    # Zero-shot ablations: last layer only vs mid-to-upper multi-layer average
    zs_last = compute_zeroshot_vectors(layer_embeddings, [num_layers - 1])
    mid_upper_layers = list(range(num_layers // 2, num_layers))
    zs_multilayer = compute_zeroshot_vectors(layer_embeddings, mid_upper_layers)

    # Official Artist-disjoint test evaluation (apples-to-apples)
    test_mask = (df["split"] == "test").to_numpy()
    test_df = df[test_mask].reset_index(drop=True)
    pool_ids = df["track_id"].to_numpy(dtype=np.int64)
    pool_genres = df["genre"].tolist()
    pool_artists = df["artist_id"].to_numpy(dtype=np.int64)
    test_ids = test_df["track_id"].to_numpy(dtype=np.int64)
    test_genres = test_df["genre"].tolist()
    test_artists = test_df["artist_id"].to_numpy(dtype=np.int64)

    eval_summary: dict[str, Any] = {
        "protocol": "FMA-small Artist-disjoint split (official, apples-to-apples with eval_protocol_v2)",
        "seed": SEED,
        "backbone": MODEL_NAME,
        "pooling": "multilayer_5s_mean_std",
        "num_layers": num_layers,
        "embed_dim": embed_dim,
        "hidden_dim": HIDDEN_DIM,
        "proj_dim": PROJ_DIM,
        "extraction_stats": extraction_stats,
        "best_val_config": best_cfg,
        "validation_sweep": sweep_results,
        "learned_layer_weights": [round(float(w), 6) for w in learned_weights],
        "counts": {
            "total_evaluated_pool": int(len(df)),
            "training": int((df["split"] == "training").sum()),
            "validation": int((df["split"] == "validation").sum()),
            "test_queries": int(len(test_df)),
        },
        "baselines_from_repo": {
            "v1_audio_only_p10": 0.289875,
            "v1_enhanced_audio_only_p10": 0.300375,
            "v2_supervised_p10": 0.398000,
        },
        "v3_mert_zeroshot_last_layer": {},
        "v3_mert_zeroshot_multilayer": {},
        "v3_mert_supervised": {},
    }

    for excl in (True, False):
        key = "exclude_same_artist" if excl else "include_same_artist"
        eval_summary["v3_mert_zeroshot_last_layer"][key] = evaluate_retrieval(
            zs_last, pool_ids, pool_genres, pool_artists,
            zs_last[test_mask], test_ids, test_genres, test_artists,
            k=10, exclude_same_artist=excl, with_ci=False,
        )
        eval_summary["v3_mert_zeroshot_multilayer"][key] = evaluate_retrieval(
            zs_multilayer, pool_ids, pool_genres, pool_artists,
            zs_multilayer[test_mask], test_ids, test_genres, test_artists,
            k=10, exclude_same_artist=excl, with_ci=False,
        )
        eval_summary["v3_mert_supervised"][key] = evaluate_retrieval(
            proj_embeddings, pool_ids, pool_genres, pool_artists,
            proj_embeddings[test_mask], test_ids, test_genres, test_artists,
            k=10, exclude_same_artist=excl, with_ci=True,
        )

    print("\n=== PAPER-GRADE TEST SUMMARY (Official Artist-Disjoint FMA-small) ===", flush=True)
    print(f"v1 Audio Only (repo baseline):           P@10 = 0.2899", flush=True)
    print(f"v2 Supervised (repo baseline):           P@10 = 0.3980", flush=True)
    for label, section in (
        ("v3 MERT-330M Zero-Shot (Last Layer)", eval_summary["v3_mert_zeroshot_last_layer"]),
        ("v3 MERT-330M Zero-Shot (Multi-Layer)", eval_summary["v3_mert_zeroshot_multilayer"]),
        ("v3 MERT-330M Supervised (Ours)", eval_summary["v3_mert_supervised"]),
    ):
        e = section["exclude_same_artist"]
        inc = section["include_same_artist"]
        print(
            f"{label:38s} | excl_art: P@10={e['precision_at_10']:.4f} MAP@10={e['map_at_10']:.4f} MRR={e['mrr']:.4f} "
            f"| incl_art: P@10={inc['precision_at_10']:.4f} MAP@10={inc['map_at_10']:.4f} MRR={inc['mrr']:.4f}",
            flush=True,
        )

    # Clean up temporary checkpoint shards so /kaggle/working/ has ONLY the 3 compact outputs
    shard_dir = work_dir / "mert_ckpt_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)

    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
            "config": {
                "model_name": MODEL_NAME,
                "sample_rate": SAMPLE_RATE,
                "max_duration_s": MAX_DURATION_S,
                "chunk_duration_s": CHUNK_DURATION_S,
                "pooling": "multilayer_5s_mean_std",
                "per_layer_norm": True,
                "num_layers": num_layers,
                "embed_dim": embed_dim,
                "hidden_dim": HIDDEN_DIM,
                "proj_dim": PROJ_DIM,
                "dropout": float(best_cfg["dropout"]),
                "seed": SEED,
                "best_val_config": best_cfg,
                "learned_layer_weights": [round(float(w), 6) for w in learned_weights],
            },
        },
        work_dir / "mert_v3_projection.pt",
    )
    np.savez_compressed(
        work_dir / "fma_mert_v3_embeddings.npz",
        track_ids=pool_ids,
        embeddings=proj_embeddings,
    )
    with (work_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print("[done] Saved ONLY 3 compact outputs to", work_dir, flush=True)


if __name__ == "__main__":
    main()
