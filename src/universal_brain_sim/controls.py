"""Negative controls for the Universal Brain connectome simulator.

CellSim / ESMFold2-Sim discipline: any claimed neuroanatomical structure
or perturbation response must beat controls that destroy the signal while
preserving the exact simulator machinery and operator scale.

Controls provided:
- ``shuffled_operator``: permute parcel identities jointly on rows and columns.
  Preserves the exact eigenspectrum and edge-weight multiset, destroys anatomy.
- ``random_operator``: symmetric Gaussian matrix with matched spectral norm
  and zero diagonal.
- ``size_only_similarity``: pairwise similarity derived solely from scalar
  parcel Frobenius norms ``||W_i||_F``, isolating any parcel-size confound.
"""

from __future__ import annotations

import numpy as np

from .operator import BrainOperator, build_coupling_operator


def shuffled_operator(brain_op: BrainOperator, seed: int = 0) -> BrainOperator:
    """Jointly permute rows and columns of ``similarity`` and ``operator``."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(brain_op.n_regions)
    idx = np.ix_(perm, perm)
    return BrainOperator(
        similarity=brain_op.similarity[idx],
        operator=brain_op.operator[idx],
        parcel_norms=brain_op.parcel_norms[perm],
        modality_embeddings=brain_op.modality_embeddings,
        mode=f"{brain_op.mode}_shuffled",
        spectral_cap=brain_op.spectral_cap,
        top_k=brain_op.top_k,
        source_model=f"{brain_op.source_model}:shuffled(seed={seed})",
    )


def random_operator(brain_op: BrainOperator, seed: int = 0) -> BrainOperator:
    """Symmetric Gaussian control matched in shape and spectral norm."""
    rng = np.random.default_rng(seed)
    n = brain_op.n_regions
    raw = rng.normal(0.0, 1.0, size=(n, n))
    sym = 0.5 * (raw + raw.T)
    np.fill_diagonal(sym, 1.0)
    # Match off-diagonal scale to real similarity
    iu = np.triu_indices(n, k=1)
    real_std = float(np.std(brain_op.similarity[iu]))
    sym_std = float(np.std(sym[iu]))
    if sym_std > 1e-12 and real_std > 0.0:
        sym = sym * (real_std / sym_std)
    np.fill_diagonal(sym, 1.0)
    op = build_coupling_operator(
        sym,
        spectral_cap=brain_op.operator_norm if brain_op.operator_norm > 0 else brain_op.spectral_cap,
        top_k=brain_op.top_k,
    )
    return BrainOperator(
        similarity=sym,
        operator=op,
        parcel_norms=brain_op.parcel_norms.copy(),
        modality_embeddings=brain_op.modality_embeddings,
        mode=f"{brain_op.mode}_random",
        spectral_cap=brain_op.spectral_cap,
        top_k=brain_op.top_k,
        source_model=f"{brain_op.source_model}:random(seed={seed})",
    )


def size_only_similarity(parcel_norms: np.ndarray) -> np.ndarray:
    """Pairwise similarity from scalar parcel norms ``-||W_i||_F - ||W_j||_F|``."""
    fn = np.asarray(parcel_norms, dtype=np.float64).ravel()
    sim = -np.abs(fn[:, None] - fn[None, :])
    return sim


def size_only_operator(brain_op: BrainOperator) -> BrainOperator:
    """Build a ``BrainOperator`` whose coupling comes solely from scalar parcel norms."""
    sim = size_only_similarity(brain_op.parcel_norms)
    # Center to zero-mean off-diagonal so spectral scaling is comparable
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    mean_off = float(sim[iu].mean())
    std_off = float(sim[iu].std())
    if std_off > 1e-12:
        sim_z = (sim - mean_off) / std_off
    else:
        sim_z = sim - mean_off
    np.fill_diagonal(sim_z, 1.0)
    op = build_coupling_operator(
        sim_z,
        spectral_cap=brain_op.spectral_cap,
        top_k=brain_op.top_k,
    )
    return BrainOperator(
        similarity=sim,
        operator=op,
        parcel_norms=brain_op.parcel_norms.copy(),
        modality_embeddings=brain_op.modality_embeddings,
        mode="size_only_control",
        spectral_cap=brain_op.spectral_cap,
        top_k=brain_op.top_k,
        source_model=f"{brain_op.source_model}:size_only",
    )
