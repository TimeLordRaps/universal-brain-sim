"""Oscillatory Stuart-Landau / Hopf neural-mass dynamics & exact Torch replay.

Extends the specification-first, fail-closed trace-gated simulator-extraction
contract (building on weight-compiled execution in Zhang et al., 2026 /
Lindner et al., 2023) from fixed-point relaxation to whole-brain oscillatory
dynamics (Deco et al., 2017):
    z_{t+1} = z_t + dt * ((mu + i * omega - |z_t|^2) * z_t + g * (A @ z_t) + u_t)

where z_t in C^N is represented as real/imaginary components (x_t, y_t) in R^{N x 2},
mu is the bifurcation parameter (mu < 0 = damped oscillatory regime used in
whole-brain fMRI/MEG modeling), omega is the vector of intrinsic angular
frequencies (rad/s), g >= 0 is the global coupling gain, and A is the
extracted contractive BrainOperator.

Includes:
  - ``HopfBrain``: Pure-NumPy specification (with focal stimulation & lesioning)
  - ``CompiledHopfBrain``: Exact frozen PyTorch nn.Module replay (0 SGD)
  - ``verify_hopf_replay``: Fail-closed trace gate (rel_err < 1e-2, corr > 0.99)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn

from .operator import spectral_norm
from .torch_brain import SPEC_CORRELATION, SPEC_RELATIVE_ERROR


@dataclass(frozen=True)
class HopfBrain:
    """Pure-NumPy specification of coupled Stuart-Landau / Hopf oscillators."""

    operator: np.ndarray
    freq_hz: np.ndarray | float = 10.0
    mu: float = -0.5
    coupling_gain: float = 0.25
    dt: float = 0.005
    integrator: Literal["euler", "rk4"] = "euler"

    def __post_init__(self) -> None:
        op = np.asarray(self.operator, dtype=np.float64)
        if op.ndim != 2 or op.shape[0] != op.shape[1] or op.shape[0] == 0:
            raise ValueError(f"operator must be square non-empty 2D, got {op.shape}")
        if not np.all(np.isfinite(op)):
            raise ValueError("operator must be finite")
        sn = spectral_norm(op)
        if sn >= 1.0:
            raise ValueError(f"operator must be contractive (||A||_2 < 1), got {sn:.6f}")

        n = op.shape[0]
        if np.ndim(self.freq_hz) == 0:
            f_arr = np.full(n, float(self.freq_hz), dtype=np.float64)
        else:
            f_arr = np.asarray(self.freq_hz, dtype=np.float64).ravel()
            if f_arr.shape != (n,):
                raise ValueError(f"freq_hz must have length {n}, got {f_arr.shape}")
        if not np.all(np.isfinite(f_arr)) or np.any(f_arr < 0.0):
            raise ValueError("freq_hz must be finite and non-negative")

        mu = float(self.mu)
        g = float(self.coupling_gain)
        dt = float(self.dt)
        if not math.isfinite(mu):
            raise ValueError("mu must be finite")
        if not math.isfinite(g) or g < 0.0:
            raise ValueError("coupling_gain must be finite and non-negative")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.integrator not in ("euler", "rk4"):
            raise ValueError(f"integrator must be 'euler' or 'rk4', got {self.integrator!r}")

        object.__setattr__(self, "operator", op)
        object.__setattr__(self, "freq_hz", f_arr)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "coupling_gain", g)
        object.__setattr__(self, "dt", dt)

    @property
    def n_regions(self) -> int:
        return int(self.operator.shape[0])

    @property
    def omega(self) -> np.ndarray:
        return 2.0 * np.pi * self.freq_hz

    def _rhs(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        x = z[:, 0]
        y = z[:, 1]
        r2 = x * x + y * y
        w = self.omega
        ax = self.operator @ x
        ay = self.operator @ y
        dx = (self.mu - r2) * x - w * y + self.coupling_gain * ax + u[:, 0]
        dy = (self.mu - r2) * y + w * x + self.coupling_gain * ay + u[:, 1]
        return np.stack([dx, dy], axis=-1)

    def check_stability(self) -> dict[str, float | bool]:
        """Compute explicit-integrator linear step-size stability metric."""
        op_norm = spectral_norm(self.operator)
        max_rate = abs(self.mu) + float(np.max(self.omega)) + self.coupling_gain * op_norm
        cfl = self.dt * max_rate
        return {
            "cfl": float(cfl),
            "max_angular_freq_rad_s": float(np.max(self.omega)),
            "euler_linearly_stable": bool(cfl < 1.0),
            "rk4_linearly_stable": bool(cfl < 2.78),
        }

    def step(self, state: np.ndarray, drive: np.ndarray) -> np.ndarray:
        """Advance state ``(N, 2)`` [real, imag] by one step (euler or rk4)."""
        z = np.asarray(state, dtype=np.float64)
        u = np.asarray(drive, dtype=np.float64)
        if z.shape != (self.n_regions, 2):
            raise ValueError(f"state must have shape ({self.n_regions}, 2), got {z.shape}")
        if u.shape != (self.n_regions, 2):
            raise ValueError(f"drive must have shape ({self.n_regions}, 2), got {u.shape}")

        if self.integrator == "euler":
            return z + self.dt * self._rhs(z, u)
        dt = self.dt
        k1 = self._rhs(z, u)
        k2 = self._rhs(z + 0.5 * dt * k1, u)
        k3 = self._rhs(z + 0.5 * dt * k2, u)
        k4 = self._rhs(z + dt * k3, u)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def trace(
        self,
        drive_seq: np.ndarray,
        state: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run ``T`` steps given ``drive_seq`` of shape ``(T, N, 2)`` or ``(N, 2)``."""
        d = np.asarray(drive_seq, dtype=np.float64)
        if d.ndim == 2:
            raise ValueError("Pass drive_seq of shape (T, N, 2)")
        if d.ndim != 3 or d.shape[1:] != (self.n_regions, 2):
            raise ValueError(f"drive_seq must have shape (T, {self.n_regions}, 2), got {d.shape}")

        cur = (
            np.zeros((self.n_regions, 2), dtype=np.float64)
            if state is None
            else np.asarray(state, dtype=np.float64)
        )
        rows = [cur]
        for t in range(d.shape[0]):
            cur = self.step(cur, d[t])
            rows.append(cur)
        return np.stack(rows, axis=0)

    def lesion(
        self,
        regions: int | Sequence[int],
        *,
        mode: Literal["both", "outgoing", "incoming"] = "both",
    ) -> "HopfBrain":
        """Return a lesioned ``HopfBrain`` with target region edges zeroed."""
        idx = [regions] if isinstance(regions, (int, np.integer)) else [int(r) for r in regions]
        op = self.operator.copy()
        if mode in ("both", "outgoing"):
            op[:, idx] = 0.0
        if mode in ("both", "incoming"):
            op[idx, :] = 0.0
        return HopfBrain(
            operator=op,
            freq_hz=self.freq_hz,
            mu=self.mu,
            coupling_gain=self.coupling_gain,
            dt=self.dt,
            integrator=self.integrator,
        )


class CompiledHopfBrain(nn.Module):
    """Exact frozen PyTorch replay of ``HopfBrain`` (zero SGD)."""

    def __init__(
        self,
        reference: HopfBrain,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.n_regions = reference.n_regions
        self.mu = float(reference.mu)
        self.coupling_gain = float(reference.coupling_gain)
        self.dt = float(reference.dt)
        self.integrator = reference.integrator

        self.coupling = nn.Linear(
            self.n_regions, self.n_regions, bias=False, device=device, dtype=dtype
        )
        with torch.no_grad():
            self.coupling.weight.copy_(
                torch.as_tensor(reference.operator, dtype=dtype, device=device)
            )
        self.coupling.weight.requires_grad_(False)
        self.register_buffer(
            "omega",
            torch.as_tensor(reference.omega, dtype=dtype, device=device),
        )

    def _rhs(self, state: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
        x = state[:, 0]
        y = state[:, 1]
        r2 = x * x + y * y
        ax = self.coupling(x)
        ay = self.coupling(y)
        dx = (self.mu - r2) * x - self.omega * y + self.coupling_gain * ax + drive[:, 0]
        dy = (self.mu - r2) * y + self.omega * x + self.coupling_gain * ay + drive[:, 1]
        return torch.stack([dx, dy], dim=-1)

    def step(self, state: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
        if self.integrator == "euler":
            return state + self.dt * self._rhs(state, drive)
        dt = self.dt
        k1 = self._rhs(state, drive)
        k2 = self._rhs(state + 0.5 * dt * k1, drive)
        k3 = self._rhs(state + 0.5 * dt * k2, drive)
        k4 = self._rhs(state + dt * k3, drive)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def forward(
        self,
        drive_seq: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cur = (
            torch.zeros((self.n_regions, 2), dtype=drive_seq.dtype, device=drive_seq.device)
            if state is None
            else state
        )
        rows = [cur]
        for t in range(drive_seq.shape[0]):
            cur = self.step(cur, drive_seq[t])
            rows.append(cur)
        return torch.stack(rows, dim=0)


def verify_hopf_replay(
    reference: HopfBrain,
    probe_drives: Sequence[np.ndarray],
    rel_tol: float = SPEC_RELATIVE_ERROR,
    corr_tol: float = SPEC_CORRELATION,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> dict:
    """Fail-closed trace gate for ``CompiledHopfBrain`` vs ``HopfBrain``."""
    compiled = CompiledHopfBrain(reference, dtype=dtype, device=device)
    spec_all, torch_all = [], []
    for d in probe_drives:
        d_np = np.asarray(d, dtype=np.float64)
        st = reference.trace(d_np)
        spec_all.append(st.ravel())
        with torch.no_grad():
            tt = compiled(torch.as_tensor(d_np, dtype=dtype, device=device)).cpu().numpy()
        torch_all.append(tt.ravel())

    a = np.concatenate(torch_all)
    b = np.concatenate(spec_all)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise RuntimeError("CompiledHopfBrain failed trace gate: non-finite values encountered")
    max_rel = float(np.abs(a - b).max() / max(1.0, float(np.abs(b).max())))
    corr = (
        1.0 if np.allclose(a, b) else float(np.corrcoef(a, b)[0, 1])
    )
    ok = max_rel < rel_tol and corr > corr_tol
    result = {
        "passed": bool(ok),
        "max_relative_error": max_rel,
        "min_correlation": corr,
        "n_probes": len(probe_drives),
        "steps": int(probe_drives[0].shape[0]),
        "dtype": str(dtype),
    }
    if not ok:
        raise RuntimeError(
            f"CompiledHopfBrain failed trace gate: rel_err={max_rel:.3e} "
            f"(tol {rel_tol}), corr={corr:.6f} (tol {corr_tol})"
        )
    return result
