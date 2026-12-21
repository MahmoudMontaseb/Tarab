"""Offline MERT-v1-330M (v3) catalog index loader and optional local clip embedder."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from tarb.retrieval import CosineKNNIndex

V3_EMBEDDINGS_FILENAME = "fma_mert_v3_embeddings.npz"
V3_PROJECTION_FILENAME = "mert_v3_projection.pt"
V3_METRICS_FILENAME = "eval_metrics.json"
DEFAULT_MERT_MODEL_NAME = "m-a-p/MERT-v1-330M"

_MERT_SAMPLE_RATE = 24000
_MERT_MAX_DURATION_S = 30.0
_MERT_CHUNK_DURATION_S = 5.0
_MERT_CHUNK_SAMPLES = int(_MERT_SAMPLE_RATE * _MERT_CHUNK_DURATION_S)
_MERT_MAX_SAMPLES = int(_MERT_SAMPLE_RATE * _MERT_MAX_DURATION_S)


def _read_v3_metrics_summary(metrics_path: Path) -> dict[str, Any]:
    """Read optional paper metrics summary from eval_metrics.json."""
    if not metrics_path.is_file():
        return {}
    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    sup = raw.get("v3_mert_supervised") or {}
    excl = sup.get("exclude_same_artist") or {}
    incl = sup.get("include_same_artist") or {}
    return {
        "backbone": raw.get("backbone", DEFAULT_MERT_MODEL_NAME),
        "pooling": raw.get("pooling", "multilayer_5s_mean_std"),
        "proj_dim": raw.get("proj_dim"),
        "test_p10_excl_artist": excl.get("precision_at_10"),
        "test_p10_incl_artist": incl.get("precision_at_10"),
    }


def _load_validated_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate track_ids and embeddings arrays from a v3 NPZ archive."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"v3 MERT embeddings file not found: {npz_path}")

    with np.load(npz_path) as archive:
        if "track_ids" not in archive or "embeddings" not in archive:
            raise ValueError("v3 embeddings archive must contain 'track_ids' and 'embeddings'")
        raw_ids = np.asarray(archive["track_ids"], dtype=np.int64)
        raw_vecs = np.asarray(archive["embeddings"], dtype=np.float64)

    if raw_ids.ndim != 1 or raw_vecs.ndim != 2 or raw_ids.shape[0] != raw_vecs.shape[0]:
        raise ValueError("v3 embeddings archive has mismatched track_ids and embeddings shapes")
    if not bool(np.all(np.isfinite(raw_vecs))):
        raise ValueError("v3 embeddings contain non-finite values")
    return raw_ids, raw_vecs


def load_v3_catalog_index(
    v3_model_dir: Path,
    catalog_track_ids: Sequence[int],
) -> tuple[CosineKNNIndex, dict[str, Any]]:
    """Load precomputed v3 MERT embeddings aligned to catalog track IDs."""
    model_dir = Path(v3_model_dir)
    raw_ids, raw_vecs = _load_validated_npz(model_dir / V3_EMBEDDINGS_FILENAME)

    row_by_id = {int(tid): idx for idx, tid in enumerate(raw_ids.tolist())}
    aligned_ids = [int(tid) for tid in catalog_track_ids if int(tid) in row_by_id]
    if not aligned_ids:
        raise ValueError("No overlap between v3 embeddings and catalog track IDs")

    aligned_vecs = np.stack([raw_vecs[row_by_id[tid]] for tid in aligned_ids], axis=0)
    meta = {
        "protocol_version": "mert_v3",
        "backbone": DEFAULT_MERT_MODEL_NAME,
        "proj_dim": int(aligned_vecs.shape[1]),
        "indexed_tracks": len(aligned_ids),
        **_read_v3_metrics_summary(model_dir / V3_METRICS_FILENAME),
    }
    return CosineKNNIndex(aligned_ids, aligned_vecs), meta


def slice_waveform_into_5s_chunks(wave: np.ndarray) -> list[np.ndarray]:
    """Slice a 24 kHz mono waveform into fixed 5-second MERT pretraining windows."""
    clipped = np.asarray(wave[:_MERT_MAX_SAMPLES], dtype=np.float32)
    length = clipped.shape[0]
    if length <= _MERT_CHUNK_SAMPLES:
        padded = np.zeros(_MERT_CHUNK_SAMPLES, dtype=np.float32)
        padded[:length] = clipped
        return [padded]

    chunks: list[np.ndarray] = []
    start = 0
    while start + _MERT_CHUNK_SAMPLES <= length:
        chunks.append(clipped[start : start + _MERT_CHUNK_SAMPLES])
        start += _MERT_CHUNK_SAMPLES

    if length - start >= int(1.5 * _MERT_SAMPLE_RATE):
        chunks.append(clipped[length - _MERT_CHUNK_SAMPLES : length])
    return chunks


def _is_hf_model_cached(model_name: str) -> bool:
    """Check local Hugging Face cache for a model snapshot without network I/O."""
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    )
    snapshots_dir = cache_root / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    for snap in snapshots_dir.iterdir():
        if snap.is_dir() and (snap / "config.json").is_file():
            if any(snap.glob("*.bin")) or any(snap.glob("*.safetensors")):
                return True
    return False


def _build_projection_head(config: dict[str, Any]) -> Any:
    """Instantiate the layer-weighted MLP projection head matching training config."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    num_layers = int(config["num_layers"])
    embed_dim = int(config["embed_dim"])
    hidden_dim = int(config["hidden_dim"])
    proj_dim = int(config["proj_dim"])
    dropout = float(config.get("dropout", 0.35))

    class _LayerWeightedHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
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

        def forward(self, layer_feats: torch.Tensor) -> torch.Tensor:
            normed = F.layer_norm(layer_feats, (embed_dim,))
            weights = F.softmax(self.layer_weights, dim=0)
            pooled = torch.einsum("l,bld->bd", weights, normed)
            return F.normalize(self.net(self.in_drop(self.in_norm(pooled))), p=2, dim=-1)

    return _LayerWeightedHead()


def _load_backbone_offline(model_name: str, device: Any) -> tuple[Any, Any]:
    """Load MERT processor and backbone strictly from local Hugging Face cache."""
    from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        model_name, trust_remote_code=True, local_files_only=True
    )
    hf_cfg = AutoConfig.from_pretrained(
        model_name, trust_remote_code=True, local_files_only=True
    )
    # Patch attribute expected by transformers >= 4.44 when loading MERT custom code.
    if not hasattr(hf_cfg, "conv_pos_batch_norm"):
        hf_cfg.conv_pos_batch_norm = False
    backbone = AutoModel.from_pretrained(
        model_name, config=hf_cfg, trust_remote_code=True, local_files_only=True
    ).to(device)
    backbone.eval()
    return processor, backbone


class MERTv3Embedder:
    """Lazy, strictly offline MERT-v1-330M + projection head embedder for uploaded clips."""

    def __init__(self, projection_path: Path, model_name: str = DEFAULT_MERT_MODEL_NAME) -> None:
        self.projection_path = Path(projection_path)
        self.model_name = model_name
        self._loaded = False
        self._device: Any = None
        self._processor: Any = None
        self._backbone: Any = None
        self._head: Any = None

    @property
    def is_ready_offline(self) -> bool:
        """True when both projection weights and local HF backbone snapshot exist."""
        return self.projection_path.is_file() and _is_hf_model_cached(self.model_name)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.projection_path.is_file():
            raise FileNotFoundError(f"v3 projection weights not found: {self.projection_path}")

        import torch

        checkpoint = torch.load(self.projection_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "config" not in checkpoint or "state_dict" not in checkpoint:
            raise ValueError("Invalid v3 projection checkpoint format: expected 'config' and 'state_dict'")

        config = checkpoint["config"]
        model_name = str(config.get("model_name", self.model_name))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        processor, backbone = _load_backbone_offline(model_name, device)
        head = _build_projection_head(config)
        head.load_state_dict(checkpoint["state_dict"])
        head = head.to(device).eval()

        self._device = device
        self._processor = processor
        self._backbone = backbone
        self._head = head
        self._loaded = True

    def embed_audio_file(self, audio_path: Path) -> np.ndarray:
        """Compute a 256-D L2-normalized v3 embedding for an uploaded audio clip."""
        import librosa
        import torch

        self._ensure_loaded()
        wave, _ = librosa.load(
            str(audio_path), sr=_MERT_SAMPLE_RATE, mono=True, duration=_MERT_MAX_DURATION_S
        )
        chunks = slice_waveform_into_5s_chunks(wave)
        inputs = self._processor(
            chunks, sampling_rate=_MERT_SAMPLE_RATE, return_tensors="pt", padding=True
        )
        input_values = inputs["input_values"].to(self._device)

        use_fp16 = self._device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast(
            device_type=self._device.type, enabled=use_fp16, dtype=torch.float16
        ):
            outputs = self._backbone(input_values=input_values, output_hidden_states=True)
            hidden = torch.stack(outputs.hidden_states, dim=0).float()
            flat = hidden.reshape(hidden.shape[0], -1, hidden.shape[-1])
            layer_feats = torch.cat(
                [flat.mean(dim=1), flat.std(dim=1, unbiased=False)], dim=-1
            ).unsqueeze(0)
            projected = self._head(layer_feats).squeeze(0).cpu().numpy()

        return projected.astype(np.float64)
