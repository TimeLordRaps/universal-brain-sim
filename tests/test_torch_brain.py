"""Tests for CompiledBrain PyTorch replay and the fail-closed trace gate."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from universal_brain_sim.dynamics import ReferenceBrain
from universal_brain_sim.operator import build_coupling_operator
from universal_brain_sim.torch_brain import (
    CompiledBrain,
    passes_trace_spec,
    verify_torch_replay,
)


def _make_ref(nonlinearity: str = "linear", leak: float = 0.0) -> ReferenceBrain:
    rng = np.random.default_rng(7)
    m = rng.normal(size=(16, 16))
    op = build_coupling_operator(0.5 * (m + m.T), spectral_cap=0.75)
    readout = rng.normal(size=(8, 16))
    return ReferenceBrain(op, readout=readout, leak=leak, nonlinearity=nonlinearity)


@pytest.mark.parametrize(
    "nonlinearity,leak",
    [("linear", 0.0), ("linear", 0.5), ("tanh", 0.5), ("hill", 0.5)],
)
def test_trace_gate_passes_to_machine_precision(nonlinearity: str, leak: float) -> None:
    ref = _make_ref(nonlinearity=nonlinearity, leak=leak)
    rng = np.random.default_rng(1)
    probes = [rng.normal(size=16) for _ in range(3)]
    res = verify_torch_replay(ref, probes, steps=16, dtype=torch.float64)
    assert res["passed"] is True
    assert res["max_relative_error"] < 1e-12
    assert res["min_correlation"] > 0.999999999
    assert passes_trace_spec(ref, probes, steps=16)


def test_trace_gate_fails_closed_on_corrupted_weights(monkeypatch) -> None:
    ref = _make_ref("linear", 0.0)
    probes = [np.ones(16)]
    orig_init = CompiledBrain.__init__

    def corrupted_init(self, reference, dtype=torch.float64, device="cpu"):
        orig_init(self, reference, dtype=dtype, device=device)
        with torch.no_grad():
            self.coupling.weight.mul_(0.1)

    monkeypatch.setattr(CompiledBrain, "__init__", corrupted_init)
    with pytest.raises(RuntimeError, match="failed trace gate"):
        verify_torch_replay(ref, probes, steps=16)


def test_autograd_sensitivity_matches_finite_difference() -> None:
    ref = _make_ref("tanh", 0.4)
    compiled = CompiledBrain(ref, dtype=torch.float64)
    u = np.random.default_rng(9).normal(size=16)
    grad = compiled.sensitivity(u, target_output=3, steps=12)

    eps = 1e-6
    fd = np.zeros_like(u)
    for j in range(16):
        up = u.copy(); up[j] += eps
        um = u.copy(); um[j] -= eps
        fp = ref.read(ref.trace(up, steps=12)[-1])[3]
        fm = ref.read(ref.trace(um, steps=12)[-1])[3]
        fd[j] = (fp - fm) / (2.0 * eps)

    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-6)
