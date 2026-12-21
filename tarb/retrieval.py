"""Separate fit/transform standardization and exact cosine KNN retrieval."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVC

from tarb.schema import FEATURE_NAMES, SCHEMA_VERSION

ENHANCED_MODEL_FILENAME = "enhanced_retriever_dev.joblib"
ENHANCED_META_FILENAME = "enhanced_retriever_dev.json"
ENHANCED_SHA256_FILENAME = "enhanced_retriever_dev.sha256"


@dataclass(frozen=True)
class NeighborResult:
    """Single ranked retrieval neighbor."""

    track_id: int
    cosine_distance: float
    cosine_similarity: float


class AudioPreprocessor:
    """Z-score standardizer with strictly separate `fit` and `transform`."""

    def __init__(
        self,
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        feature_names: Sequence[str] = FEATURE_NAMES,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.mean_: np.ndarray | None = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale_: np.ndarray | None = (
            None if scale is None else np.asarray(scale, dtype=np.float64)
        )

    @property
    def is_fitted(self) -> bool:
        return self.mean_ is not None and self.scale_ is not None

    def _validate_matrix(self, matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D matrix, got shape {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} columns, got {arr.shape[1]}")
        if arr.shape[0] == 0:
            raise ValueError("Matrix must contain at least one row")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Feature matrix contains non-finite values")
        return arr

    def fit(self, matrix: np.ndarray) -> AudioPreprocessor:
        """Fit per-feature mean and population std on development/training rows only."""
        arr = self._validate_matrix(matrix)
        mean = np.mean(arr, axis=0, dtype=np.float64)
        std = np.std(arr, axis=0, ddof=0, dtype=np.float64)
        scale = np.where(std > 0.0, std, 1.0)
        self.mean_ = mean
        self.scale_ = scale
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """Transform rows using previously fitted mean and scale."""
        if not self.is_fitted or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("AudioPreprocessor must be fitted before transform()")
        arr = self._validate_matrix(matrix)
        transformed = (arr - self.mean_) / self.scale_
        if not bool(np.all(np.isfinite(transformed))):
            raise RuntimeError("Standardized features contain non-finite values")
        return transformed

    def save(self, path: Path) -> None:
        if not self.is_fitted or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Cannot save an unfitted AudioPreprocessor")
        payload = {
            "feature_names": list(self.feature_names),
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: Path,
        expected_feature_names: Sequence[str] | None = FEATURE_NAMES,
    ) -> AudioPreprocessor:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Scaler JSON payload must be an object")
        raw_names = payload.get("feature_names")
        if (
            not isinstance(raw_names, list)
            or not raw_names
            or not all(isinstance(name, str) for name in raw_names)
            or len(set(raw_names)) != len(raw_names)
        ):
            raise ValueError("Scaler feature_names must be a non-empty list of unique strings")
        feature_names = tuple(raw_names)
        if expected_feature_names is not None and feature_names != tuple(expected_feature_names):
            raise ValueError(
                "Scaler feature_names do not match expected schema order"
            )
        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)
        expected_shape = (len(feature_names),)
        if mean.shape != expected_shape or scale.shape != expected_shape:
            raise ValueError("Invalid scaler parameter dimensions")
        if not bool(np.all(np.isfinite(mean))) or not bool(np.all(np.isfinite(scale))):
            raise ValueError("Scaler parameters contain non-finite values")
        if bool(np.any(scale <= 0.0)):
            raise ValueError("Scaler scale values must be strictly positive")
        return cls(mean=mean, scale=scale, feature_names=feature_names)


def _normalize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0.0
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return matrix / safe_norms, nonzero


def compute_exact_cosine_distances(
    query_vector: np.ndarray,
    candidate_matrix: np.ndarray,
) -> np.ndarray:
    """Compute exact float64 cosine distances in [0.0, 2.0]."""
    raw_q = np.asarray(query_vector, dtype=np.float64)
    if raw_q.ndim == 2 and raw_q.shape[0] == 1:
        q = raw_q[0]
    elif raw_q.ndim == 1:
        q = raw_q
    else:
        raise ValueError(f"Expected 1-D or (1, D) query_vector, got shape {raw_q.shape}")

    candidates = np.asarray(candidate_matrix, dtype=np.float64)
    if candidates.ndim != 2 or candidates.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {q.shape[0]}, candidates have {candidates.shape}"
        )
    if not bool(np.all(np.isfinite(q))) or not bool(np.all(np.isfinite(candidates))):
        raise ValueError("Vectors contain non-finite values")

    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return np.ones(candidates.shape[0], dtype=np.float64)

    q_unit = q / q_norm
    c_unit, c_nonzero = _normalize_rows(candidates)
    sims = c_unit @ q_unit
    sims = np.where(c_nonzero, sims, 0.0)
    return np.clip(1.0 - sims, 0.0, 2.0)


class CosineKNNIndex:
    """Exact cosine KNN index with ID-based self-exclusion and deterministic tie-breaking."""

    def __init__(self, track_ids: Sequence[int], vectors: np.ndarray) -> None:
        ids = [int(tid) for tid in track_ids]
        mat = np.asarray(vectors, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != len(ids):
            raise ValueError("track_ids length must match vectors row count")
        if len(ids) != len(set(ids)):
            raise ValueError("track_ids must be unique")
        if mat.shape[0] > 0 and not bool(np.all(np.isfinite(mat))):
            raise ValueError("Candidate vectors contain non-finite values")

        self.track_ids: tuple[int, ...] = tuple(ids)
        self.vectors: np.ndarray = mat
        self._id_to_idx: dict[int, int] = {tid: i for i, tid in enumerate(self.track_ids)}

    def __len__(self) -> int:
        return len(self.track_ids)

    def query_by_vector(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        query_track_id: int | None = None,
        exclude_track_ids: Iterable[int] | None = None,
    ) -> list[NeighborResult]:
        """Rank candidates by exact cosine distance, excluding query and excluded IDs."""
        if k <= 0:
            raise ValueError("k must be positive")
        if len(self.track_ids) == 0:
            return []

        excluded: set[int] = {int(tid) for tid in (exclude_track_ids or ())}
        if query_track_id is not None:
            excluded.add(int(query_track_id))

        dists = compute_exact_cosine_distances(query_vector, self.vectors)

        ranked = [
            (float(dists[i]), tid)
            for i, tid in enumerate(self.track_ids)
            if tid not in excluded
        ]
        # Documented deterministic tie rule: ascending cosine_distance, then ascending track_id.
        ranked.sort(key=lambda pair: (pair[0], pair[1]))

        return [
            NeighborResult(
                track_id=tid,
                cosine_distance=dist,
                cosine_similarity=1.0 - dist,
            )
            for dist, tid in ranked[:k]
        ]

    def query_by_id(
        self,
        track_id: int,
        k: int = 10,
        exclude_track_ids: Iterable[int] | None = None,
    ) -> list[NeighborResult]:
        """Query using a track's stored vector, always excluding `track_id`."""
        tid = int(track_id)
        if tid not in self._id_to_idx:
            raise KeyError(f"Track ID {tid} is not in the index")
        row_idx = self._id_to_idx[tid]
        return self.query_by_vector(
            query_vector=self.vectors[row_idx],
            k=k,
            query_track_id=tid,
            exclude_track_ids=exclude_track_ids,
        )


def _validate_audio_matrix(matrix: np.ndarray, expected_cols: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D audio matrix, got shape {arr.shape}")
    if arr.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} audio features, got {arr.shape[1]}")
    if arr.shape[0] == 0:
        raise ValueError("Audio matrix must contain at least one row")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Audio feature matrix contains non-finite values")
    return arr


def chroma_feature_indices(feature_names: Sequence[str] = FEATURE_NAMES) -> tuple[int, ...]:
    """Return the ordered indices of the 12 mean STFT chroma pitch-class columns."""
    indices = tuple(
        idx
        for idx, name in enumerate(feature_names)
        if name.startswith("chroma_") and name.endswith("_mean")
    )
    if len(indices) != 12:
        raise ValueError(f"Expected exactly 12 chroma mean columns, found {len(indices)}")
    return indices


def sort_chroma_descending(
    X_audio: np.ndarray,
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> np.ndarray:
    """Sort the 12 chroma pitch-class means descending per track for key invariance."""
    arr = _validate_audio_matrix(X_audio, len(feature_names))
    chroma_idx = list(chroma_feature_indices(feature_names))
    out = arr.copy()
    out[:, chroma_idx] = np.sort(out[:, chroma_idx], axis=1)[:, ::-1]
    return out


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    unit, nonzero = _normalize_rows(matrix)
    return np.where(nonzero[:, None], unit, 0.0)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _resolve_confined_artifact(base_dir: Path, filename: str) -> Path:
    resolved_base = base_dir.resolve()
    target = (resolved_base / filename).resolve()
    if not target.is_relative_to(resolved_base):
        raise ValueError(f"Artifact path escapes model directory: {filename!r}")
    if not target.is_file():
        raise FileNotFoundError(f"Required v2 retriever artifact missing: {target}")
    return target


def _parse_sha256_manifest(manifest_path: Path, expected_filename: str) -> str:
    lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("SHA-256 manifest must contain exactly one digest entry")
    parts = lines[0].split()
    if len(parts) != 2:
        raise ValueError("Malformed SHA-256 manifest line")
    digest, filename = parts[0].lower(), parts[1]
    if filename != expected_filename:
        raise ValueError(f"SHA-256 manifest filename mismatch: expected {expected_filename!r}, got {filename!r}")
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("SHA-256 manifest contains an invalid hex digest")
    return digest


class EnhancedAudioRetriever:
    """Key-invariant Yeo-Johnson SongDNA encoder with optional cold-start audio RBF-SVM.

    Transform methods physically accept only the 54-column raw audio feature matrix `X_audio`
    and never take ground-truth genre labels.
    """

    def __init__(
        self,
        svm_c: float = 1.0,
        alpha: float = 1.0,
        random_state: int = 20261231,
        feature_names: Sequence[str] = FEATURE_NAMES,
    ) -> None:
        if not np.isfinite(svm_c) or float(svm_c) <= 0.0:
            raise ValueError(f"svm_c must be finite and positive, got {svm_c}")
        if not np.isfinite(alpha) or float(alpha) < 0.0:
            raise ValueError(f"alpha must be finite and non-negative, got {alpha}")
        self.svm_c = float(svm_c)
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self._power_transformer: PowerTransformer | None = None
        self._svc: SVC | None = None
        self.genre_order_: tuple[str, ...] = ()

    @property
    def is_fitted(self) -> bool:
        return self._power_transformer is not None

    @property
    def has_classifier(self) -> bool:
        return self._svc is not None

    def fit(
        self,
        X_audio: np.ndarray,
        y_genre: Sequence[str] | None = None,
    ) -> EnhancedAudioRetriever:
        """Fit key-invariant Yeo-Johnson transformer and optional audio-only RBF-SVM."""
        X_key_inv = sort_chroma_descending(X_audio, self.feature_names)
        transformer = PowerTransformer(method="yeo-johnson", standardize=True)
        Z = np.asarray(transformer.fit_transform(X_key_inv), dtype=np.float64)
        if not bool(np.all(np.isfinite(Z))):
            raise RuntimeError("Power-transformed audio matrix contains non-finite values")
        self._power_transformer = transformer

        if y_genre is None:
            self._svc = None
            self.genre_order_ = ()
            return self

        y_arr = np.asarray([str(g) for g in y_genre], dtype=object)
        if y_arr.shape[0] != Z.shape[0]:
            raise ValueError("y_genre length must match X_audio row count")
        svc = SVC(
            kernel="rbf",
            C=self.svm_c,
            gamma="scale",
            probability=True,
            random_state=self.random_state,
        )
        svc.fit(Z, y_arr)
        self._svc = svc
        self.genre_order_ = tuple(str(label) for label in svc.classes_)
        return self

    def with_alpha(self, alpha: float) -> EnhancedAudioRetriever:
        """Return a view sharing fitted parameters with a different probability weight alpha."""
        if not self.is_fitted:
            raise RuntimeError("EnhancedAudioRetriever must be fitted before calling with_alpha()")
        clone = EnhancedAudioRetriever(
            svm_c=self.svm_c,
            alpha=float(alpha),
            random_state=self.random_state,
            feature_names=self.feature_names,
        )
        clone._power_transformer = self._power_transformer
        clone._svc = self._svc
        clone.genre_order_ = self.genre_order_
        return clone

    def _transform_power(self, X_audio: np.ndarray) -> np.ndarray:
        if self._power_transformer is None:
            raise RuntimeError("EnhancedAudioRetriever must be fitted before transform()")
        X_key_inv = sort_chroma_descending(X_audio, self.feature_names)
        Z = np.asarray(self._power_transformer.transform(X_key_inv), dtype=np.float64)
        if not bool(np.all(np.isfinite(Z))):
            raise RuntimeError("Power-transformed features contain non-finite values")
        return Z

    def transform_audio_only(self, X_audio: np.ndarray) -> np.ndarray:
        """Return L2-normalized 54-D key-invariant Yeo-Johnson audio vectors (zero genre)."""
        return _l2_normalize_rows(self._transform_power(X_audio))

    def predict_genre_proba(self, X_audio: np.ndarray) -> np.ndarray:
        """Predict audio-inferred genre probabilities strictly from 54-D raw SongDNA."""
        if self._svc is None:
            raise RuntimeError("Cold-start RBF-SVM classifier was not fitted")
        Z = self._transform_power(X_audio)
        probs = np.asarray(self._svc.predict_proba(Z), dtype=np.float64)
        if not bool(np.all(np.isfinite(probs))):
            raise RuntimeError("Predicted genre probabilities contain non-finite values")
        return probs

    def transform_cold_start(self, X_audio: np.ndarray) -> np.ndarray:
        """Return cold-start vectors [a_tilde(x_audio), alpha * p_hat(genre | x_audio)]."""
        if self._svc is None:
            raise RuntimeError("Cold-start RBF-SVM classifier was not fitted")
        Z = self._transform_power(X_audio)
        a_tilde = _l2_normalize_rows(Z)
        p_hat = np.asarray(self._svc.predict_proba(Z), dtype=np.float64)
        return np.hstack([a_tilde, float(self.alpha) * p_hat])

    def save(self, model_dir: Path) -> dict[str, str]:
        """Serialize fitted retriever with sibling JSON metadata and SHA-256 integrity manifest."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted EnhancedAudioRetriever")
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        model_path = out_dir / ENHANCED_MODEL_FILENAME
        meta_path = out_dir / ENHANCED_META_FILENAME
        sha_path = out_dir / ENHANCED_SHA256_FILENAME

        bundle = {
            "protocol_version": "eval_protocol_v2",
            "schema_version": SCHEMA_VERSION,
            "feature_names": list(self.feature_names),
            "svm_c": self.svm_c,
            "alpha": self.alpha,
            "random_state": self.random_state,
            "genre_order": list(self.genre_order_),
            "power_transformer": self._power_transformer,
            "svc": self._svc,
        }
        joblib.dump(bundle, model_path, compress=3)
        digest = _sha256_bytes(model_path.read_bytes())

        sha_path.write_text(f"{digest}  {ENHANCED_MODEL_FILENAME}\n", encoding="utf-8")
        meta_payload = {
            "protocol_version": "eval_protocol_v2",
            "schema_version": SCHEMA_VERSION,
            "feature_names": list(self.feature_names),
            "svm_c": self.svm_c,
            "alpha": self.alpha,
            "random_state": self.random_state,
            "genre_order": list(self.genre_order_),
            "artifact_filename": ENHANCED_MODEL_FILENAME,
            "artifact_sha256": digest,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return {
            "model_joblib": str(model_path),
            "model_meta_json": str(meta_path),
            "model_sha256": str(sha_path),
            "artifact_sha256": digest,
        }

    @classmethod
    def load(
        cls,
        model_dir: Path,
        expected_feature_names: Sequence[str] | None = FEATURE_NAMES,
    ) -> EnhancedAudioRetriever:
        """Verify SHA-256 manifest and path confinement before loading the v2 retriever."""
        base_dir = Path(model_dir)
        model_path = _resolve_confined_artifact(base_dir, ENHANCED_MODEL_FILENAME)
        meta_path = _resolve_confined_artifact(base_dir, ENHANCED_META_FILENAME)
        sha_path = _resolve_confined_artifact(base_dir, ENHANCED_SHA256_FILENAME)

        manifest_sha = _parse_sha256_manifest(sha_path, ENHANCED_MODEL_FILENAME)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("v2 retriever metadata JSON must be an object")
        meta_sha = str(meta.get("artifact_sha256", "")).lower()

        actual_sha = _sha256_bytes(model_path.read_bytes())
        if not hmac.compare_digest(actual_sha, manifest_sha) or not hmac.compare_digest(actual_sha, meta_sha):
            raise ValueError("SHA-256 integrity verification failed for enhanced v2 retriever artifact")

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict):
            raise ValueError("Invalid v2 retriever bundle structure")

        feature_names = tuple(bundle.get("feature_names", ()))
        if expected_feature_names is not None and feature_names != tuple(expected_feature_names):
            raise ValueError("v2 retriever feature_names do not match expected schema order")

        transformer = bundle.get("power_transformer")
        svc = bundle.get("svc")
        if not isinstance(transformer, PowerTransformer):
            raise ValueError("v2 retriever bundle is missing a valid PowerTransformer")
        if svc is not None and not isinstance(svc, SVC):
            raise ValueError("v2 retriever bundle contains an invalid SVC object")

        retriever = cls(
            svm_c=float(bundle["svm_c"]),
            alpha=float(bundle["alpha"]),
            random_state=int(bundle["random_state"]),
            feature_names=feature_names,
        )
        retriever._power_transformer = transformer
        retriever._svc = svc
        retriever.genre_order_ = tuple(str(g) for g in bundle.get("genre_order", ()))
        return retriever
