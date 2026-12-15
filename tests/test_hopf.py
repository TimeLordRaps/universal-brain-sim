"""Tests for oscillatory Stuart-Landau / Hopf neural-mass dynamics & trace gate."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from universal_brain_sim.hopf import CompiledHopfBrain, HopfBrain, verify_hopf_replay
from universal_brain_sim.operator import build_coupling_operator


def _make_hopf(n: int = 16, seed: int = 0) -> HopfBrain:
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, n))
    op = build_coupling_operator(0.5 * (m + m.T), spectral_cap=0.6)
    return HopfBrain(operator=op, freq_hz=10.0, mu=-0.5, coupling_gain=0.3, dt=0.005)


def test_hopf_trace_gate_passes_at_machine_precision() -> None:
    ref = _make_hopf(16)
    rng = np.random.default_rng(42)
    probes = [rng.normal(0.0, 0.2, size=(25, 16, 2)) for _ in range(3)]
    res = verify_hopf_replay(ref, probes, dtype=torch.float64)
    assert res["passed"] is True
    assert res["max_relative_error"] < 1e-12
    assert res["min_correlation"] > 0.999999999


def test_hopf_trace_gate_fails_closed_on_mismatch(monkeypatch) -> None:
    ref = HopfBrain(
        _make_hopf(12).operator, freq_hz=10.0, mu=-0.5, coupling_gain=2.0, dt=0.005
    )
    probes = [np.random.default_rng(1).normal(0.0, 1.5, size=(50, 12, 2))]
    orig = CompiledHopfBrain.__init__

    def bad_init(self, reference, dtype=torch.float64, device="cpu"):
        orig(self, reference, dtype=dtype, device=device)
        with torch.no_grad():
            self.coupling.weight.zero_()

    monkeypatch.setattr(CompiledHopfBrain, "__init__", bad_init)
    with pytest.raises(RuntimeError, match="failed trace gate"):
        verify_hopf_replay(ref, probes)


def test_hopf_oscillatory_impulse_decays_and_propagates() -> None:
    ref = _make_hopf(12)
    # 10 Hz oscillatory drive at region 0
    t = np.arange(100) * ref.dt
    drive = np.zeros((100, 12, 2))
    drive[:, 0, 0] = np.cos(2.0 * np.pi * 10.0 * t)
    drive[:, 0, 1] = np.sin(2.0 * np.pi * 10.0 * t)
    tr = ref.trace(drive)
    assert tr.shape == (101, 12, 2)
    assert np.all(np.isfinite(tr))
    # Contralateral/coupled regions oscillate with nonzero amplitude
    amp_others = np.sqrt(tr[-20:, 1:, 0] ** 2 + tr[-20:, 1:, 1] ** 2).mean()
    assert amp_others > 1e-3


def test_hopf_rk4_trace_gate_and_high_freq_stability() -> None:
    op = _make_hopf(12).operator
    ref_rk4 = HopfBrain(
        operator=op, freq_hz=40.0, mu=-0.5, coupling_gain=0.3, dt=0.005, integrator="rk4"
    )
    stab = ref_rk4.check_stability()
    assert stab["euler_linearly_stable"] is False
    assert stab["rk4_linearly_stable"] is True

    rng = np.random.default_rng(7)
    probes = [rng.normal(0.0, 0.2, size=(20, 12, 2)) for _ in range(2)]
    res = verify_hopf_replay(ref_rk4, probes, dtype=torch.float64)
    assert res["passed"] is True
    assert res["max_relative_error"] < 1e-12
    assert res["min_correlation"] > 0.999999999

    # At 40 Hz with dt=0.005, Euler blows up / inflates while RK4 remains bounded
    ref_euler = HopfBrain(
        operator=op, freq_hz=40.0, mu=-0.5, coupling_gain=0.3, dt=0.005, integrator="euler"
    )
    drive = np.zeros((100, 12, 2))
    drive[0, 0, 0] = 0.5
    with np.errstate(over="ignore", invalid="ignore"):
        tr_euler = ref_euler.trace(drive)
    tr_rk4 = ref_rk4.trace(drive)
    amp_euler = np.linalg.norm(tr_euler[-1])
    amp_rk4 = np.linalg.norm(tr_rk4[-1])
    assert np.isfinite(amp_rk4) and amp_rk4 < 0.5
    assert amp_euler > amp_rk4 * 5.0 or not np.isfinite(amp_euler)
