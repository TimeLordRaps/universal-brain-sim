"""Tests for the pure-NumPy ReferenceBrain dynamical specification."""

from __future__ import annotations

import numpy as np
import pytest

from universal_brain_sim.dynamics import ReferenceBrain
from universal_brain_sim.operator import build_coupling_operator


def _make_op(n: int = 12, cap: float = 0.7, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, n))
    return build_coupling_operator(0.5 * (m + m.T), spectral_cap=cap)


def test_linear_trace_converges_to_exact_fixed_point() -> None:
    op = _make_op(16, cap=0.75)
    brain = ReferenceBrain(op, leak=0.0, nonlinearity="linear")
    u = np.random.default_rng(3).normal(size=16)

    fp = brain.fixed_point(u)
    tr = brain.trace(u, steps=80)
    assert tr.shape == (81, 16)
    np.testing.assert_allclose(tr[-1], fp, rtol=1e-7, atol=1e-7)
    # Fixed-point equation: x* = u + A x*
    np.testing.assert_allclose(fp, u + op @ fp, rtol=1e-12, atol=1e-12)


def test_leaky_linear_shares_exact_fixed_point() -> None:
    op = _make_op(10, cap=0.6)
    u = np.ones(10)
    fp_direct = ReferenceBrain(op, leak=0.0, nonlinearity="linear").fixed_point(u)
    brain_leaky = ReferenceBrain(op, leak=0.4, nonlinearity="linear")
    tr = brain_leaky.trace(u, steps=120)
    np.testing.assert_allclose(tr[-1], fp_direct, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("nonlinearity", ["tanh", "hill"])
def test_nonlinear_regimes_remain_bounded(nonlinearity: str) -> None:
    op = _make_op(12, cap=0.8)
    brain = ReferenceBrain(op, leak=0.5, nonlinearity=nonlinearity, hill_scale=1.0)
    u = np.full(12, 10.0)
    tr = brain.trace(u, steps=40)
    assert np.all(np.isfinite(tr))
    assert np.linalg.norm(tr[-1]) < 1e3


def test_lesion_silences_target_region_edges() -> None:
    op = _make_op(10, cap=0.7)
    brain = ReferenceBrain(op)
    lesioned = brain.lesion([2, 5], mode="both")
    np.testing.assert_allclose(lesioned.operator[:, [2, 5]], 0.0)
    np.testing.assert_allclose(lesioned.operator[[2, 5], :], 0.0)
    # Original remains immutable
    assert np.any(brain.operator[:, 2] != 0.0)


def test_stimulate_displaces_target_region_strongly() -> None:
    op = _make_op(12, cap=0.5)
    brain = ReferenceBrain(op)
    tr = brain.stimulate(4, amplitude=2.0, steps=20)
    assert abs(tr[-1, 4]) > np.mean(np.abs(tr[-1]))


def test_resolvent_fc_and_steady_state_covariance() -> None:
    op = _make_op(12, cap=0.6)
    brain = ReferenceBrain(op)
    res = brain.resolvent_fc(zero_diagonal=True)
    assert res.shape == (12, 12)
    np.testing.assert_allclose(res, res.T, atol=1e-14)
    np.testing.assert_allclose(np.diag(res), 0.0, atol=1e-14)
    # Column j of (I - A)^{-1} equals fixed_point(e_j)
    e3 = np.zeros(12)
    e3[3] = 1.0
    fp3 = brain.fixed_point(e3)
    np.testing.assert_allclose(res[:, 3], np.where(np.arange(12) == 3, 0.0, fp3), atol=1e-12)

    cov = brain.steady_state_covariance(correlation=True, zero_diagonal=True)
    assert cov.shape == (12, 12)
    np.testing.assert_allclose(cov, cov.T, atol=1e-14)
    assert np.all(np.abs(cov) <= 1.0 + 1e-12)
