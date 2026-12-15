"""Brain connectome operator extraction from Universal Brain weights.

Simulator extraction step 0: extract a structured 407-region (360 Glasser
cortical parcels: 180 Left + 180 Right, plus 47 subcortical structures)
coupling operator directly from the frozen ``facebook/universal-brain-base``
fMRI parcel projection weights ``W`` of shape ``(407, 1678, 64)``.

Each parcel ``i`` maps surface/volume vertices into a shared 64-D bottleneck
via ``W_i``. Its output Gram matrix ``G_i = W_i^T W_i`` (64 x 64) captures
the subspace orientation that parcel ``i`` writes into the shared transformer
encoder. Comparing trace-normalized (or off-diagonal-only) Gram matrices
across parcels eliminates scalar parcel-size / norm confounds and recovers
the human brain's homotopic and intra-hemispheric connectome with zero SGD.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

GramMode = Literal["off_diag", "trace_norm", "raw"]

N_GLASSER_HEMI = 180
N_GLASSER_CORTEX = 360
N_FMRI_PARCELS = 407
MODALITY_NAMES = ("eeg", "meg", "ieeg", "fmri", "fnirs")


def _require_real_2d(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values")
    return a


def spectral_norm(matrix: np.ndarray) -> float:
    """Largest singular value (operator 2-norm) of a real 2D matrix."""
    m = _require_real_2d(matrix, "matrix")
    if m.size == 0:
        return 0.0
    return float(np.linalg.norm(m, ord=2))


def parcel_gram_features(
    weights: np.ndarray,
    mode: GramMode = "off_diag",
) -> np.ndarray:
    """Compute per-parcel Gram subspace descriptors from ``W`` of shape ``(N, V, R)``.

    Parameters
    ----------
    weights:
        Parcel input projection tensor ``W`` of shape ``(N_parcels, n_vertices, rank)``.
    mode:
        - ``"off_diag"``: trace-normalized Gram matrix with diagonal zeroed
          (pure cross-channel covariance orientation; zero size/variance confound).
        - ``"trace_norm"``: trace-normalized Gram matrix ``G_i / tr(G_i)``.
        - ``"raw"``: unnormalized ``G_i = W_i^T W_i``.

    Returns
    -------
    features:
        2D float64 array of shape ``(N_parcels, rank * rank)``.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"weights must have shape (N, V, R), got {w.shape}")
    if mode not in ("off_diag", "trace_norm", "raw"):
        raise ValueError(f"Unknown Gram mode: {mode!r}")

    # G[i] = W[i].T @ W[i], shape (N, R, R)
    gram = np.einsum("nvr,nvs->nrs", w, w, optimize=True)
    if mode in ("trace_norm", "off_diag"):
        traces = np.einsum("nrr->n", gram)
        traces = np.maximum(traces, 1e-12)[:, None, None]
        gram = gram / traces
    if mode == "off_diag":
        rank = gram.shape[1]
        mask = 1.0 - np.eye(rank, dtype=np.float64)
        gram = gram * mask[None, :, :]
    return gram.reshape(w.shape[0], -1)


def centered_cosine_matrix(features: np.ndarray) -> np.ndarray:
    """Mean-centered pairwise cosine similarity matrix, shape ``(N, N)``."""
    f = _require_real_2d(features, "features")
    centered = f - f.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-12)
    sim = unit @ unit.T
    return np.clip(0.5 * (sim + sim.T), -1.0, 1.0)


def build_coupling_operator(
    similarity: np.ndarray,
    *,
    spectral_cap: float = 0.85,
    top_k: int | None = None,
    signed: bool = True,
    zero_diagonal: bool = True,
) -> np.ndarray:
    """Convert a pairwise similarity matrix into a contractive coupling operator ``A``.

    Follows the CellSim operator contract:
    1. Optionally zero the diagonal (no self-loop double-counting).
    2. Optionally clip negative similarities (unsigned excitatory-only) or
       preserve signed excitatory/inhibitory couplings.
    3. Optionally sparsify to symmetric top-k strongest couplings per region.
    4. Rescale so ``||A||_2 <= spectral_cap < 1.0`` (guaranteed contraction).
    """
    if not (0.0 < spectral_cap < 1.0):
        raise ValueError(f"spectral_cap must be in (0, 1), got {spectral_cap}")

    a = _require_real_2d(similarity, "similarity").copy()
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"similarity must be square, got {a.shape}")
    n = a.shape[0]

    if zero_diagonal:
        np.fill_diagonal(a, 0.0)
    if not signed:
        a = np.maximum(a, 0.0)

    if top_k is not None:
        if top_k < 1 or top_k >= n:
            raise ValueError(f"top_k must be in [1, {n - 1}], got {top_k}")
        mask = np.zeros_like(a, dtype=bool)
        scores = np.abs(a)
        for i in range(n):
            idx = np.argpartition(scores[i], -top_k)[-top_k:]
            mask[i, idx] = True
        # Symmetrize support so A remains symmetric
        mask = mask | mask.T
        if zero_diagonal:
            np.fill_diagonal(mask, False)
        a = np.where(mask, a, 0.0)

    a = 0.5 * (a + a.T)
    sn = spectral_norm(a)
    if sn > spectral_cap:
        a = a * (spectral_cap / sn)
    return a


def build_directed_operator(
    matrix: np.ndarray,
    *,
    spectral_cap: float = 0.50,
    top_k: int | None = 32,
    signed: bool = True,
) -> np.ndarray:
    """Build a directed (asymmetric) contractive coupling matrix ``A`` with ``||A||_2 < 1``.

    Rows represent target parcels and columns represent source parcels
    (``y = A @ x``). Keeps row-wise top-``k`` incoming couplings without
    symmetrizing ``0.5 * (A + A.T)``, preserving feedforward/feedback asymmetry.
    """
    if not (0.0 < spectral_cap < 1.0):
        raise ValueError(f"spectral_cap must be in (0, 1), got {spectral_cap}")
    a = _require_real_2d(matrix, "matrix").copy()
    if a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"matrix must be square non-empty 2D, got {a.shape}")
    np.fill_diagonal(a, 0.0)
    if not signed:
        a = np.maximum(a, 0.0)

    n = a.shape[0]
    if top_k is not None:
        if top_k < 1 or top_k >= n:
            raise ValueError(f"top_k must be in [1, {n - 1}], got {top_k}")
        mask = np.zeros_like(a, dtype=bool)
        for i in range(n):
            idx = np.argsort(np.abs(a[i]))[-top_k:]
            mask[i, idx] = True
        np.fill_diagonal(mask, False)
        a = np.where(mask, a, 0.0)

    sn = spectral_norm(a)
    if sn > spectral_cap:
        a = a * (spectral_cap / sn)
    return a


@dataclass(frozen=True)
class BrainOperator:
    """Immutable connectome operator bundle extracted from a frozen checkpoint.

    Attributes
    ----------
    similarity:
        Raw centered cosine connectome matrix, shape ``(N, N)``.
    operator:
        Contractive coupling matrix ``A`` with ``||A||_2 < 1.0``, shape ``(N, N)``.
    parcel_norms:
        Per-parcel Frobenius norms ``||W_i||_F``, shape ``(N,)``, retained for
        size-confound negative controls.
    modality_embeddings:
        Optional ``(5, D)`` array of modality embeddings (EEG, MEG, iEEG, fMRI, fNIRS).
    mode:
        Gram extraction mode used to build ``similarity``.
    spectral_cap:
        Target spectral norm cap applied to ``operator``.
    top_k:
        Optional top-k sparsification parameter (``None`` for dense).
    source_model:
        Provenance string identifying the frozen checkpoint.
    """

    similarity: np.ndarray
    operator: np.ndarray
    parcel_norms: np.ndarray
    modality_embeddings: np.ndarray | None = None
    mode: str = "off_diag"
    spectral_cap: float = 0.85
    top_k: int | None = None
    source_model: str = "facebook/universal-brain-base"

    def __post_init__(self) -> None:
        sim = _require_real_2d(self.similarity, "similarity")
        op = _require_real_2d(self.operator, "operator")
        if sim.shape != op.shape or sim.shape[0] != sim.shape[1]:
            raise ValueError("similarity and operator must be square with matching shapes")
        norms = np.asarray(self.parcel_norms, dtype=np.float64).ravel()
        if norms.shape != (sim.shape[0],):
            raise ValueError(f"parcel_norms must have length {sim.shape[0]}, got {norms.shape}")
        sn = spectral_norm(op)
        if not np.isfinite(sn) or sn >= 1.0:
            raise ValueError(f"operator must be contractive (||A||_2 < 1), got {sn:.6f}")
        mod = None
        if self.modality_embeddings is not None:
            mod = _require_real_2d(self.modality_embeddings, "modality_embeddings")
        object.__setattr__(self, "similarity", sim)
        object.__setattr__(self, "operator", op)
        object.__setattr__(self, "parcel_norms", norms)
        object.__setattr__(self, "modality_embeddings", mod)

    @property
    def n_regions(self) -> int:
        return int(self.operator.shape[0])

    @property
    def operator_norm(self) -> float:
        return spectral_norm(self.operator)

    def with_operator(
        self,
        *,
        spectral_cap: float | None = None,
        top_k: int | None = None,
        signed: bool = True,
    ) -> "BrainOperator":
        """Rebuild the contractive coupling matrix ``A`` from the stored similarity."""
        cap = self.spectral_cap if spectral_cap is None else spectral_cap
        op = build_coupling_operator(
            self.similarity,
            spectral_cap=cap,
            top_k=top_k,
            signed=signed,
        )
        return BrainOperator(
            similarity=self.similarity,
            operator=op,
            parcel_norms=self.parcel_norms,
            modality_embeddings=self.modality_embeddings,
            mode=self.mode,
            spectral_cap=cap,
            top_k=top_k,
            source_model=self.source_model,
        )

    def save(self, path: str | Path) -> Path:
        """Save the compact operator bundle to a ``.npz`` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "similarity": self.similarity.astype(np.float64),
            "operator": self.operator.astype(np.float64),
            "parcel_norms": self.parcel_norms.astype(np.float64),
            "mode": np.array(self.mode),
            "spectral_cap": np.array(self.spectral_cap, dtype=np.float64),
            "top_k": np.array(-1 if self.top_k is None else int(self.top_k), dtype=np.int64),
            "source_model": np.array(self.source_model),
        }
        if self.modality_embeddings is not None:
            payload["modality_embeddings"] = self.modality_embeddings.astype(np.float64)
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BrainOperator":
        """Load a saved ``BrainOperator`` bundle from ``.npz``."""
        with np.load(path, allow_pickle=False) as data:
            top_k_raw = int(data["top_k"])
            top_k = None if top_k_raw < 0 else top_k_raw
            mod = data["modality_embeddings"] if "modality_embeddings" in data else None
            return cls(
                similarity=data["similarity"],
                operator=data["operator"],
                parcel_norms=data["parcel_norms"],
                modality_embeddings=mod,
                mode=str(data["mode"].item()),
                spectral_cap=float(data["spectral_cap"]),
                top_k=top_k,
                source_model=str(data["source_model"].item()),
            )


def fuse_operators(
    operators: Sequence[BrainOperator],
    weights: Sequence[float] | None = None,
    *,
    spectral_cap: float | None = None,
    top_k: int | None = None,
    signed: bool = True,
    source_model: str = "multi_scale_ensemble",
) -> BrainOperator:
    """Fuse multiple ``BrainOperator`` bundles via weighted similarity averaging.

    Combines coarse-bottleneck network organization (e.g., ``xtiny``) with
    fine-grained parcel specificity (e.g., ``base``) and/or ``up_proj``-weighted
    subspace metrics into a single contractive ``BrainOperator``.
    """
    ops = list(operators)
    if not ops:
        raise ValueError("operators must be non-empty")

    n_regions = ops[0].n_regions
    for op in ops[1:]:
        if op.n_regions != n_regions:
            raise ValueError(
                f"All operators must have {n_regions} regions, got {op.n_regions}"
            )

    if weights is None:
        w = np.full(len(ops), 1.0 / len(ops), dtype=np.float64)
    else:
        w = np.asarray(list(weights), dtype=np.float64)
        if w.shape != (len(ops),):
            raise ValueError(f"weights must have length {len(ops)}, got {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("weights must be finite and non-negative")
        total = float(w.sum())
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")
        w = w / total

    sim = np.zeros((n_regions, n_regions), dtype=np.float64)
    norms = np.zeros(n_regions, dtype=np.float64)
    for weight, op in zip(w, ops):
        sim += weight * op.similarity
        norms += weight * op.parcel_norms
    sim = np.clip(0.5 * (sim + sim.T), -1.0, 1.0)

    cap = ops[-1].spectral_cap if spectral_cap is None else spectral_cap
    coupled = build_coupling_operator(
        sim,
        spectral_cap=cap,
        top_k=top_k,
        signed=signed,
    )
    return BrainOperator(
        similarity=sim,
        operator=coupled,
        parcel_norms=norms,
        modality_embeddings=ops[-1].modality_embeddings,
        mode="ensemble",
        spectral_cap=cap,
        top_k=top_k,
        source_model=source_model,
    )
