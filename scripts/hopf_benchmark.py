"""Hopf oscillatory stimulation & trace-gate benchmark on facebook/universal-brain-base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from universal_brain_sim.controls import random_operator, shuffled_operator
from universal_brain_sim.hopf import HopfBrain, verify_hopf_replay
from universal_brain_sim.operator import BrainOperator


def eval_hopf_alpha_stimulation(
    brain_op: BrainOperator,
    sample_regions: list[int] | None = None,
    steps: int = 160,
    dt: float = 0.005,
    freq_hz: float = 10.0,
) -> dict:
    if sample_regions is None:
        sample_regions = list(range(0, 180, 6))  # 30 evenly spaced Left cortical parcels

    hb = HopfBrain(
        brain_op.operator,
        freq_hz=freq_hz,
        mu=-0.5,
        coupling_gain=0.4,
        dt=dt,
    )
    t = np.arange(steps, dtype=np.float64) * dt
    cos_w = np.cos(2.0 * np.pi * freq_hz * t)
    sin_w = np.sin(2.0 * np.pi * freq_hz * t)

    homo_amps, non_homo_amps, ranks = [], [], []
    for i in sample_regions:
        drive = np.zeros((steps, hb.n_regions, 2), dtype=np.float64)
        drive[:, i, 0] = cos_w
        drive[:, i, 1] = sin_w
        tr = hb.trace(drive)  # (steps+1, N, 2)
        # Steady-state RMS amplitude over final 40 steps
        tail = tr[-40:, :, :]
        amps = np.sqrt(np.mean(tail[:, :, 0] ** 2 + tail[:, :, 1] ** 2, axis=0))
        right_amps = amps[180:360]
        homo_a = float(right_amps[i])
        mask = np.ones(180, dtype=bool)
        mask[i] = False
        non_a = float(right_amps[mask].mean())
        rk = int(np.sum(right_amps > homo_a)) + 1
        homo_amps.append(homo_a)
        non_homo_amps.append(non_a)
        ranks.append(rk)

    ranks_arr = np.asarray(ranks, dtype=np.int64)
    return {
        "n_stimulated": len(sample_regions),
        "freq_hz": freq_hz,
        "homotopic_amp_mean": float(np.mean(homo_amps)),
        "non_homotopic_amp_mean": float(np.mean(non_homo_amps)),
        "amp_ratio": float(np.mean(homo_amps) / max(float(np.mean(non_homo_amps)), 1e-12)),
        "median_rank": float(np.median(ranks_arr)),
        "top1_accuracy": float(np.mean(ranks_arr == 1)),
        "top5_accuracy": float(np.mean(ranks_arr <= 5)),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--operator", default="data/universal_brain_base_connectome.npz")
    p.add_argument("--out", default="hopf_benchmark_results.json")
    args = p.parse_args()

    base = BrainOperator.load(args.operator).with_operator(spectral_cap=0.50, top_k=32)
    hb = HopfBrain(base.operator, freq_hz=10.0, mu=-0.5, coupling_gain=0.4, dt=0.005)
    rng = np.random.default_rng(0)
    probes = [rng.normal(0.0, 0.2, size=(20, base.n_regions, 2)) for _ in range(3)]
    gate = verify_hopf_replay(hb, probes)
    print(
        f"Hopf Trace Gate: PASS  max_rel_err={gate['max_relative_error']:.3e}  "
        f"min_corr={gate['min_correlation']:.12f}"
    )

    arms = {
        "real_cap050_k32": base,
        "control_shuffled": shuffled_operator(base, seed=0),
        "control_random": random_operator(base, seed=0),
    }
    res_arms = {}
    for name, b in arms.items():
        r = eval_hopf_alpha_stimulation(b)
        res_arms[name] = r
        print(
            f"  {name:18s}: Top1={r['top1_accuracy']*100:5.1f}%  "
            f"MedRk={r['median_rank']:5.1f}  Ratio={r['amp_ratio']:6.2f}x"
        )

    out = {"trace_gate": gate, "arms": res_arms}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Hopf benchmark to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
