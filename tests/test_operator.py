"""Tests for BrainOperator and Gram subspace connectome extraction."""

from __future__ import annotations

import numpy as np
import pytest

from universal_brain_sim.extract import project_weights_through_up
from universal_brain_sim.operator import (
    BrainOperator,
    build_coupling_operator,
    centered_cosine_matrix,
    fuse_operators,
    parcel_gram_features,
    spectral_norm,
)


def _synthetic_weights(n_parcels: int = 20, n_verts: int = 32, rank: int = 8) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.0, 1.0, size=(n_parcels, n_verts, rank))


@pytest.mark.parametrize("mode", ["off_diag", "trace_norm", "raw"])
def test_parcel_gram_features_shapes_and_invariance(mode: str) -> None:
    w = _synthetic_weights(12, 24, 6)
    feats = parcel_gram_features(w, mode=mode)
    assert feats.shape == (12, 36)
    assert np.all(np.isfinite(feats))

    if mode in ("trace_norm", "off_diag"):
        # Scaling each parcel's weights by arbitrary positive factors must NOT change features
        scales = np.linspace(0.5, 5.0, 12)[:, None, None]
        feats_scaled = parcel_gram_features(w * scales, mode=mode)
        np.testing.assert_allclose(feats_scaled, feats, rtol=1e-12, atol=1e-12)


def test_build_coupling_operator_contractive_and_symmetric() -> None:
    w = _synthetic_weights(16, 20, 6)
    sim = centered_cosine_matrix(parcel_gram_features(w, mode="off_diag"))
    op_dense = build_coupling_operator(sim, spectral_cap=0.8)
    assert op_dense.shape == (16, 16)
    np.testing.assert_allclose(op_dense, op_dense.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(op_dense), 0.0, atol=1e-14)
    assert spectral_norm(op_dense) <= 0.8 + 1e-12

    op_sparse = build_coupling_operator(sim, spectral_cap=0.75, top_k=4)
    np.testing.assert_allclose(op_sparse, op_sparse.T, atol=1e-14)
    assert spectral_norm(op_sparse) <= 0.75 + 1e-12
    assert np.count_nonzero(op_sparse) < np.count_nonzero(op_dense)


def test_brain_operator_rejects_non_contractive() -> None:
    sim = np.eye(4)
    bad_op = np.eye(4) * 1.05
    with pytest.raises(ValueError, match="contractive"):
        BrainOperator(similarity=sim, operator=bad_op, parcel_norms=np.ones(4))


def test_brain_operator_save_load_roundtrip(tmp_path) -> None:
    w = _synthetic_weights(10, 16, 4)
    sim = centered_cosine_matrix(parcel_gram_features(w, mode="off_diag"))
    op = build_coupling_operator(sim, spectral_cap=0.85, top_k=3)
    norms = np.linalg.norm(w.reshape(10, -1), axis=1)
    mods = np.random.default_rng(1).normal(size=(5, 16))
    bundle = BrainOperator(
        similarity=sim,
        operator=op,
        parcel_norms=norms,
        modality_embeddings=mods,
        mode="off_diag",
        spectral_cap=0.85,
        top_k=3,
        source_model="synthetic-test",
    )
    path = bundle.save(tmp_path / "op.npz")
    loaded = BrainOperator.load(path)
    np.testing.assert_allclose(loaded.similarity, bundle.similarity)
    np.testing.assert_allclose(loaded.operator, bundle.operator)
    np.testing.assert_allclose(loaded.parcel_norms, bundle.parcel_norms)
    np.testing.assert_allclose(loaded.modality_embeddings, bundle.modality_embeddings)
    assert loaded.mode == "off_diag"
    assert loaded.top_k == 3
    assert loaded.source_model == "synthetic-test"


def test_fuse_operators_and_validation() -> None:
    w1 = _synthetic_weights(10, 16, 4)
    w2 = np.random.default_rng(7).normal(size=(10, 16, 4))
    op1 = BrainOperator(
        similarity=centered_cosine_matrix(parcel_gram_features(w1, mode="off_diag")),
        operator=build_coupling_operator(
            centered_cosine_matrix(parcel_gram_features(w1, mode="off_diag")), spectral_cap=0.8
        ),
        parcel_norms=np.ones(10),
    )
    op2 = BrainOperator(
        similarity=centered_cosine_matrix(parcel_gram_features(w2, mode="off_diag")),
        operator=build_coupling_operator(
            centered_cosine_matrix(parcel_gram_features(w2, mode="off_diag")), spectral_cap=0.8
        ),
        parcel_norms=np.full(10, 2.0),
    )
    fused = fuse_operators([op1, op2], weights=[0.25, 0.75], spectral_cap=0.6, top_k=3)
    np.testing.assert_allclose(fused.similarity, 0.25 * op1.similarity + 0.75 * op2.similarity)
    np.testing.assert_allclose(fused.parcel_norms, 1.75)
    assert spectral_norm(fused.operator) <= 0.6 + 1e-12
    assert fused.top_k == 3

    with pytest.raises(ValueError, match="non-empty"):
        fuse_operators([])
    with pytest.raises(ValueError, match="non-negative"):
        fuse_operators([op1, op2], weights=[-1.0, 2.0])


def test_project_weights_through_up_preserves_scale_invariance() -> None:
    w = _synthetic_weights(10, 16, 6)
    up = np.random.default_rng(9).normal(size=(24, 6))
    w_proj = project_weights_through_up(w, up)
    assert w_proj.shape == w.shape
    feats = parcel_gram_features(w_proj, mode="off_diag")
    scales = np.linspace(0.2, 4.0, 10)[:, None, None]
    feats_scaled = parcel_gram_features(project_weights_through_up(w * scales, up), mode="off_diag")
    np.testing.assert_allclose(feats_scaled, feats, rtol=1e-12, atol=1e-12)
