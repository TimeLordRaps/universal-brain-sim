"""Exact PyTorch replay of ReferenceBrain with a fail-closed trace gate.

Simulator extraction step 2: the compiled PyTorch module must reproduce the
NumPy ``ReferenceBrain`` specification's trajectories and readouts on probe
drives before any neuroscience claims are scored.

Mirrors the CellSim (``virtual_cell``) and ESMFold2-Sim (``torch_energy``)
contract:
  - ``max_relative_error < 1e-2``
  - ``min_correlation > 0.99``
  - fail-closed: ``verify_torch_replay`` raises ``RuntimeError`` on any mismatch.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .dynamics import ReferenceBrain

SPEC_RELATIVE_ERROR = 1e-2
SPEC_CORRELATION = 0.99


class CompiledBrain(nn.Module):
    """Weight-programmed PyTorch module replaying a ``ReferenceBrain`` exactly.

    Parameters are frozen (``requires_grad=False``) — zero SGD is ever run.
    Inputs ``drive`` may carry ``requires_grad=True`` to compute exact autograd
    stimulation sensitivities ``d(readout)/d(drive)``.
    """

    def __init__(
        self,
        reference: ReferenceBrain,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.n_regions = reference.n_regions
        self.n_outputs = reference.n_outputs
        self.leak = float(reference.leak)
        self.nonlinearity = reference.nonlinearity
        self.hill_scale = float(reference.hill_scale)

        self.coupling = nn.Linear(
            self.n_regions, self.n_regions, bias=False, device=device, dtype=dtype
        )
        self.readout = nn.Linear(
            self.n_regions, self.n_outputs, bias=False, device=device, dtype=dtype
        )
        with torch.no_grad():
            self.coupling.weight.copy_(
                torch.as_tensor(reference.operator, dtype=dtype, device=device)
            )
            self.readout.weight.copy_(
                torch.as_tensor(reference.readout, dtype=dtype, device=device)
            )
        self.coupling.weight.requires_grad_(False)
        self.readout.weight.requires_grad_(False)

    def phi(self, state: torch.Tensor) -> torch.Tensor:
        if self.nonlinearity == "linear":
            return state
        if self.nonlinearity == "tanh":
            return torch.tanh(state)
        return state / (self.hill_scale + state * state)

    def step(self, state: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
        coupled = self.coupling(self.phi(state))
        if self.leak == 0.0:
            return drive + coupled
        return (1.0 - self.leak) * state + self.leak * (drive + coupled)

    def trace(
        self,
        drive: torch.Tensor,
        steps: int = 20,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if steps < 1:
            raise ValueError(f"steps must be positive, got {steps}")
        if state is None:
            cur = torch.zeros_like(drive)
        else:
            cur = state
        rows = [cur]
        for _ in range(steps):
            cur = self.step(cur, drive)
            rows.append(cur)
        return torch.stack(rows, dim=0)

    def forward(
        self,
        drive: torch.Tensor,
        steps: int = 20,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return final readout after ``steps`` iterations."""
        tr = self.trace(drive, steps=steps, state=state)
        return self.readout(tr[-1])

    def sensitivity(
        self,
        drive: np.ndarray,
        target_output: int,
        steps: int = 20,
    ) -> np.ndarray:
        """Exact autograd gradient ``d(output[target_output]) / d(drive)``."""
        dtype = self.coupling.weight.dtype
        device = self.coupling.weight.device
        u = torch.tensor(
            np.asarray(drive, dtype=np.float64),
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        out = self.forward(u, steps=steps)
        (grad,) = torch.autograd.grad(out[target_output], u)
        return grad.detach().cpu().numpy()


def trace_errors(
    reference: ReferenceBrain,
    probe_drives: Sequence[np.ndarray],
    steps: int = 16,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> tuple[float, float]:
    """Compute ``(max_relative_error, min_correlation)`` of ``CompiledBrain`` vs NumPy spec."""
    if len(probe_drives) == 0:
        raise ValueError("probe_drives must be non-empty")
    compiled = CompiledBrain(reference, dtype=dtype, device=device)

    spec_traces, torch_traces = [], []
    spec_reads, torch_reads = [], []
    for u in probe_drives:
        u_np = np.asarray(u, dtype=np.float64)
        st = reference.trace(u_np, steps=steps)
        sr = reference.read(st[-1])
        spec_traces.append(st.ravel())
        spec_reads.append(sr.ravel())

        u_t = torch.as_tensor(u_np, dtype=dtype, device=device)
        with torch.no_grad():
            tt = compiled.trace(u_t, steps=steps).cpu().numpy()
            tr = compiled.readout(
                torch.as_tensor(tt[-1], dtype=dtype, device=device)
            ).cpu().numpy()
        torch_traces.append(tt.ravel())
        torch_reads.append(tr.ravel())

    st_all = np.concatenate(spec_traces)
    tt_all = np.concatenate(torch_traces)
    sr_all = np.concatenate(spec_reads)
    tr_all = np.concatenate(torch_reads)

    def rel_err(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(a - b).max() / max(1.0, float(np.abs(b).max())))

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
            return 1.0 if np.allclose(a, b) else 0.0
        return float(np.corrcoef(a, b)[0, 1])

    max_rel = max(rel_err(tt_all, st_all), rel_err(tr_all, sr_all))
    min_corr = min(corr(tt_all, st_all), corr(tr_all, sr_all))
    return max_rel, min_corr


def passes_trace_spec(
    reference: ReferenceBrain,
    probe_drives: Sequence[np.ndarray],
    steps: int = 16,
    rel_tol: float = SPEC_RELATIVE_ERROR,
    corr_tol: float = SPEC_CORRELATION,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> bool:
    max_rel, min_corr = trace_errors(
        reference, probe_drives, steps=steps, dtype=dtype, device=device
    )
    return bool(max_rel < rel_tol and min_corr > corr_tol)


def verify_torch_replay(
    reference: ReferenceBrain,
    probe_drives: Sequence[np.ndarray],
    steps: int = 16,
    rel_tol: float = SPEC_RELATIVE_ERROR,
    corr_tol: float = SPEC_CORRELATION,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> dict:
    """Fail-closed trace gate: raises ``RuntimeError`` unless replay passes."""
    max_rel, min_corr = trace_errors(
        reference, probe_drives, steps=steps, dtype=dtype, device=device
    )
    ok = max_rel < rel_tol and min_corr > corr_tol
    result = {
        "passed": bool(ok),
        "max_relative_error": max_rel,
        "min_correlation": min_corr,
        "n_probes": len(probe_drives),
        "steps": int(steps),
        "dtype": str(dtype),
        "nonlinearity": reference.nonlinearity,
        "leak": reference.leak,
    }
    if not ok:
        raise RuntimeError(
            f"CompiledBrain failed trace gate: rel_err={max_rel:.3e} "
            f"(tol {rel_tol}), corr={min_corr:.6f} (tol {corr_tol})"
        )
    return result
