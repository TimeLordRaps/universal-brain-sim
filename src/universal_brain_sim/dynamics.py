"""Pure-NumPy ReferenceBrain dynamical specification (Simulator extraction step 1).

NumPy is the specification; compiled PyTorch weights only replay it under a
fail-closed trace gate.

Supported neural dynamics modes:
1. **Linear contractive propagator** (exact CellSim analog):
       x_{t+1} = u0 + A @ x_t
   With ||A||_2 < 1, converges to the exact fixed point x* = (I - A)^{-1} u0.
2. **Leaky neural-mass / Hill-saturated propagator**:
       x_{t+1} = (1 - leak) * x_t + u0 + A @ phi(x_t)
   where ``phi(x) = x`` (linear), ``tanh(x)`` (firing-rate saturation), or
   ``x / (hill_scale + x^2)`` (bounded Hill saturation, matching CellSim's
   bounded nonlinearity).

Supported perturbations:
- **Focal stimulation** (TMS / DBS / sensory drive): nonzero drive vector ``u0``.
- **Virtual lesion / silencing**: zeroing outgoing and/or incoming rows/columns
  of ``A`` for a target region set ``L``, returning a new ``ReferenceBrain``
  to measure diaschisis (network-wide response shift).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .operator import spectral_norm

Nonlinearity = Literal["linear", "tanh", "hill"]


def _require_1d(arr: np.ndarray, dim: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (dim,):
        raise ValueError(f"{name} must have shape ({dim},), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values")
    return a


@dataclass(frozen=True)
class ReferenceBrain:
    """External NumPy specification of a brain-region dynamical simulator."""

    operator: np.ndarray
    readout: np.ndarray | None = None
    leak: float = 0.0
    nonlinearity: Nonlinearity = "linear"
    hill_scale: float = 1.0

    def __post_init__(self) -> None:
        op = np.asarray(self.operator, dtype=np.float64)
        if op.ndim != 2 or op.shape[0] != op.shape[1] or op.shape[0] == 0:
            raise ValueError(f"operator must be a non-empty square 2D array, got {op.shape}")
        if not np.all(np.isfinite(op)):
            raise ValueError("operator must contain only finite values")
        sn = spectral_norm(op)
        if sn >= 1.0:
            raise ValueError(f"operator must be contractive (||A||_2 < 1), got {sn:.6f}")

        if self.readout is None:
            ro = np.eye(op.shape[0], dtype=np.float64)
        else:
            ro = np.asarray(self.readout, dtype=np.float64)
            if ro.ndim != 2 or ro.shape[1] != op.shape[0] or ro.shape[0] == 0:
                raise ValueError(f"readout must have shape (M, {op.shape[0]}), got {ro.shape}")
            if not np.all(np.isfinite(ro)):
                raise ValueError("readout must contain only finite values")

        leak = float(self.leak)
        if not math.isfinite(leak) or not (0.0 <= leak < 1.0):
            raise ValueError(f"leak must be in [0, 1), got {leak}")

        if self.nonlinearity not in ("linear", "tanh", "hill"):
            raise ValueError(f"Unknown nonlinearity: {self.nonlinearity!r}")

        hill_scale = float(self.hill_scale)
        if not math.isfinite(hill_scale) or hill_scale <= 0.0:
            raise ValueError(f"hill_scale must be finite and positive, got {hill_scale}")

        object.__setattr__(self, "operator", op)
        object.__setattr__(self, "readout", ro)
        object.__setattr__(self, "leak", leak)
        object.__setattr__(self, "hill_scale", hill_scale)

    @property
    def n_regions(self) -> int:
        return int(self.operator.shape[0])

    @property
    def n_outputs(self) -> int:
        return int(self.readout.shape[0])

    def phi(self, state: np.ndarray) -> np.ndarray:
        """Apply the configured regional activation nonlinearity."""
        if self.nonlinearity == "linear":
            return state
        if self.nonlinearity == "tanh":
            return np.tanh(state)
        return state / (self.hill_scale + state * state)

    def step(self, state: np.ndarray, drive: np.ndarray) -> np.ndarray:
        """Advance neural state by one discrete step."""
        x = _require_1d(state, self.n_regions, "state")
        u = _require_1d(drive, self.n_regions, "drive")
        coupled = self.operator @ self.phi(x)
        if self.leak == 0.0:
            return u + coupled
        return (1.0 - self.leak) * x + self.leak * (u + coupled)

    def trace(
        self,
        drive: np.ndarray,
        steps: int = 20,
        state: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run ``steps`` iterations from ``state`` (default zero), returning ``(steps+1, N)``."""
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError(f"steps must be a positive integer, got {steps!r}")
        u = _require_1d(drive, self.n_regions, "drive")
        cur = (
            np.zeros(self.n_regions, dtype=np.float64)
            if state is None
            else _require_1d(state, self.n_regions, "state")
        )
        rows = [cur]
        for _ in range(int(steps)):
            cur = self.step(cur, u)
            rows.append(cur)
        return np.stack(rows, axis=0)

    def fixed_point(self, drive: np.ndarray, steps: int = 64) -> np.ndarray:
        """Compute the fixed point under constant ``drive``.

        For ``nonlinearity == "linear"``, solves ``(I - A) x* = u`` directly
        (exact up to LAPACK precision). For nonlinear regimes, iterates
        ``trace(drive, steps)[-1]``.
        """
        u = _require_1d(drive, self.n_regions, "drive")
        if self.nonlinearity == "linear":
            # Both leak=0 (x = u + Ax) and leak>0 (x = (1-l)x + l(u + Ax))
            # share the identical fixed point (I - A) x* = u.
            ident = np.eye(self.n_regions, dtype=np.float64)
            return np.linalg.solve(ident - self.operator, u)
        return self.trace(u, steps=steps)[-1]

    def read(self, state: np.ndarray) -> np.ndarray:
        """Project a regional state vector through ``readout``."""
        x = _require_1d(state, self.n_regions, "state")
        return self.readout @ x

    def stimulate(
        self,
        regions: int | Sequence[int],
        amplitude: float = 1.0,
        steps: int = 20,
    ) -> np.ndarray:
        """Simulate focal stimulation of one or more regions, returning the trace ``(steps+1, N)``."""
        u = np.zeros(self.n_regions, dtype=np.float64)
        idx = [regions] if isinstance(regions, (int, np.integer)) else list(regions)
        for r in idx:
            if not (0 <= int(r) < self.n_regions):
                raise IndexError(f"region index {r} out of range [0, {self.n_regions})")
            u[int(r)] = float(amplitude)
        return self.trace(u, steps=steps)

    def lesion(
        self,
        regions: int | Sequence[int],
        *,
        mode: Literal["both", "outgoing", "incoming"] = "both",
    ) -> "ReferenceBrain":
        """Return a new ``ReferenceBrain`` with the specified region(s) silenced/lesioned."""
        idx = [regions] if isinstance(regions, (int, np.integer)) else [int(r) for r in regions]
        for r in idx:
            if not (0 <= r < self.n_regions):
                raise IndexError(f"region index {r} out of range [0, {self.n_regions})")
        op = self.operator.copy()
        if mode in ("both", "outgoing"):
            op[:, idx] = 0.0
        if mode in ("both", "incoming"):
            op[idx, :] = 0.0
        return ReferenceBrain(
            operator=op,
            readout=self.readout,
            leak=self.leak,
            nonlinearity=self.nonlinearity,
            hill_scale=self.hill_scale,
        )

    def resolvent_fc(self, *, zero_diagonal: bool = True) -> np.ndarray:
        """Compute the analytical linear fixed-point resolvent ``(I - A)^{-1}``.

        Captures multi-hop network propagation across the contractive operator
        ``A`` (since ``||A||_2 < 1``, ``(I - A)^{-1} = I + A + A^2 + ...``).
        """
        ident = np.eye(self.n_regions, dtype=np.float64)
        res = np.linalg.inv(ident - self.operator)
        res = 0.5 * (res + res.T)
        if zero_diagonal:
            np.fill_diagonal(res, 0.0)
        return res

    def steady_state_covariance(
        self,
        *,
        correlation: bool = True,
        zero_diagonal: bool = True,
    ) -> np.ndarray:
        """Compute steady-state covariance ``(I - A)^{-1} (I - A)^{-T}`` under unit white noise."""
        ident = np.eye(self.n_regions, dtype=np.float64)
        res = np.linalg.inv(ident - self.operator)
        cov = res @ res.T
        cov = 0.5 * (cov + cov.T)
        if correlation:
            diag = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            cov = cov / np.outer(diag, diag)
        if zero_diagonal:
            np.fill_diagonal(cov, 0.0)
        return cov
