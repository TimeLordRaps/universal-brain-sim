"""CPU unit tests for full-trunk UniversalBrainEncoder, directed operators, and cross-modal probing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from universal_brain_sim import (
    CompiledBrain,
    ReferenceBrain,
    UniversalBrainEncoder,
    build_directed_operator,
    extract_directed_jacobian,
    probe_crossmodal_coupling,
    verify_encoder_replay,
    verify_torch_replay,
)


def _make_synthetic_encoder(n_parcels: int = 8, dim: int = 24, n_heads: int = 4, depth: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_freqs = dim // 6
    n_omega = dim // 2
    tensors = {
        "register_tokens": rng.normal(scale=0.1, size=(2, dim)),
        "encoder.norm.weight": rng.uniform(0.8, 1.2, size=(dim,)),
        "tokenizers.fmri.input_proj.module.weight": rng.normal(scale=0.2, size=(n_parcels, 4, 64)),
        "tokenizers.fmri.input_proj.module.bias": rng.normal(scale=0.05, size=(n_parcels, 64)),
        "tokenizers.fmri.input_proj.module.up.weight": rng.normal(scale=0.1, size=(dim, 64)),
        "tokenizers.fmri.encoder_modality_embed": rng.normal(scale=0.1, size=(dim,)),
        "tokenizers.fmri.encoder_pos_embeds.space.frequencies": np.geomspace(1.0, 32.0, n_freqs),
        "tokenizers.fmri.encoder_pos_embeds.time.omega": np.geomspace(0.1, 10.0, n_omega),
        "tokenizers.eeg.encoder_modality_embed": rng.normal(scale=0.1, size=(dim,)),
        "tokenizers.eeg.encoder_pos_embeds.space.positions.frequencies": np.geomspace(1.0, 32.0, n_freqs),
        "tokenizers.eeg.encoder_pos_embeds.time.omega": np.geomspace(0.1, 10.0, n_omega),
    }
    for i in range(depth):
        p = f"encoder.layers.{i}."
        tensors[p + "attention_norm.weight"] = rng.uniform(0.8, 1.2, size=(dim,))
        tensors[p + "ffn_norm.weight"] = rng.uniform(0.8, 1.2, size=(dim,))
        for k in ("wq", "wk", "wv", "wo"):
            tensors[p + f"attention.{k}.weight"] = rng.normal(scale=0.15, size=(dim, dim))
        tensors[p + "feed_forward.w1.weight"] = rng.normal(scale=0.15, size=(dim * 2, dim))
        tensors[p + "feed_forward.w2.weight"] = rng.normal(scale=0.15, size=(dim, dim * 2))
        tensors[p + "feed_forward.w3.weight"] = rng.normal(scale=0.15, size=(dim * 2, dim))

    return UniversalBrainEncoder.from_weights(
        dim=dim, n_heads=n_heads, depth=depth, tensors=tensors, dtype=torch.float64
    )


def test_encoder_trace_gate_passes_and_fails_closed() -> None:
    enc = _make_synthetic_encoder()
    rng = np.random.default_rng(1)
    toks = rng.normal(size=(2, 6, 24))
    res = verify_encoder_replay(enc, toks, rel_tol=1e-9, corr_tol=0.999999999)
    assert res["passed"] is True
    assert res["max_relative_error"] < 1e-12

    # Corrupt a single layer weight in place and verify fail-closed RuntimeError
    with torch.no_grad():
        enc.layers[0].wq.add_(0.5)
    # Since numpy_encoder_forward reads from enc's live tensors, test with mismatched tokens
    # by monkeypatching forward_tokens to inject drift
    orig = enc.forward_tokens
    enc.forward_tokens = lambda t: orig(t) + 0.5  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="failed trace gate"):
        verify_encoder_replay(enc, toks)


def test_directed_jacobian_is_asymmetric_and_state_conditioned() -> None:
    enc = _make_synthetic_encoder(n_parcels=8, dim=24)
    coords = np.random.default_rng(2).uniform(-60.0, 60.0, size=(8, 3))
    x_rest = np.zeros(8)
    x_active = np.array([2.0, -1.5, 0.5, 1.0, -2.0, 0.0, 1.5, -0.5])

    j_rest, gains = extract_directed_jacobian(enc, x_rest, centroids_mm=coords, batch_size=4)
    j_active, _ = extract_directed_jacobian(enc, x_active, centroids_mm=coords, batch_size=4)
    assert j_rest.shape == (8, 8)
    assert np.allclose(np.diag(j_rest), 0.0)
    assert np.all(gains > 0.0)
    # Directed: J != J^T
    asym = np.linalg.norm(j_rest - j_rest.T) / np.linalg.norm(j_rest)
    assert asym > 1e-3
    # State-conditioned: J(x_active) != J(x_rest)
    state_diff = np.linalg.norm(j_active - j_rest) / np.linalg.norm(j_rest)
    assert state_diff > 1e-3

    # Build contractive directed operator & run fail-closed CompiledBrain replay
    op_dir = build_directed_operator(j_rest, spectral_cap=0.50, top_k=4)
    assert np.linalg.norm(op_dir - op_dir.T) > 1e-4
    ref = ReferenceBrain(op_dir, nonlinearity="tanh", leak=0.5)
    probes = [np.random.default_rng(3).normal(size=(8,)) for _ in range(3)]
    gate = verify_torch_replay(ref, probes, dtype=torch.float64)
    assert gate["passed"] is True
    assert gate["max_relative_error"] < 1e-12


def test_crossmodal_eeg_probe_shapes_and_finite() -> None:
    enc = _make_synthetic_encoder(n_parcels=6, dim=24)
    rng = np.random.default_rng(4)
    f_coords = rng.uniform(-60.0, 60.0, size=(6, 3))
    s_coords = rng.uniform(-75.0, 75.0, size=(4, 3))
    coup = probe_crossmodal_coupling(enc, s_coords, f_coords, modality="eeg")
    assert coup.shape == (6, 4)
    assert np.all(np.isfinite(coup))
    assert np.linalg.norm(coup) > 0.0
