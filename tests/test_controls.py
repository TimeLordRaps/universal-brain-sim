"""Tests for negative controls (shuffled, random, size-only)."""

from __future__ import annotations

import numpy as np

from universal_brain_sim.controls import (
    random_operator,
    shuffled_operator,
    size_only_operator,
)
from universal_brain_sim.operator import BrainOperator, build_coupling_operator


def _make_structured_bundle(n_hemi: int = 20) -> BrainOperator:
    """Create a synthetic bilateral connectome with strong homotopic symmetry."""
    rng = np.random.default_rng(0)
    n = 2 * n_hemi
    base = rng.normal(size=(n_hemi, 32))
    # Right hemisphere is a slightly noisy copy of left hemisphere
    feats = np.vstack([base, base + 0.1 * rng.normal(size=(n_hemi, 32))])
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    sim = feats @ feats.T
    op = build_coupling_operator(sim, spectral_cap=0.8)
    norms = rng.uniform(1.0, 3.0, size=n)
    return BrainOperator(similarity=sim, operator=op, parcel_norms=norms)


def test_shuffled_preserves_spectrum_destroys_homotopy() -> None:
    real = _make_structured_bundle(20)
    shuf = shuffled_operator(real, seed=0)
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvalsh(real.operator)),
        np.sort(np.linalg.eigvalsh(shuf.operator)),
        atol=1e-12,
    )
    homo_real = np.mean(np.diag(real.similarity[:20, 20:]))
    homo_shuf = np.mean(np.diag(shuf.similarity[:20, 20:]))
    assert homo_real > 0.8
    assert homo_shuf < 0.3


def test_random_and_size_only_controls_are_contractive() -> None:
    real = _make_structured_bundle(15)
    rnd = random_operator(real, seed=0)
    sz = size_only_operator(real)
    assert rnd.operator_norm < 1.0
    assert sz.operator_norm < 1.0
    assert rnd.n_regions == real.n_regions
    assert sz.n_regions == real.n_regions
