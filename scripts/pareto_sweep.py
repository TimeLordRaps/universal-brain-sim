"""Spectral-cap and sparsity Pareto sweep (CellSim operator-shape analog).

Sweeps ``spectral_cap`` in ``{0.50, 0.70, 0.85, 0.95, 0.99}`` and ``top_k``
in ``{4, 8, 16, 32, 64, None}`` to map the tradeoff between:
  - Focal stimulation homotopic Top-1 accuracy
  - Virtual lesion diaschisis specificity
  - Resolvent condition number ``kappa(I - A)``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from universal_brain_sim.dynamics import ReferenceBrain
from universal_brain_sim.operator import BrainOperator
from universal_brain_sim.validation import (
    evaluate_stimulation_propagation,
    evaluate_virtual_lesion_diaschisis,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--operator", default="data/universal_brain_base_connectome.npz")
    p.add_argument("--out", default="pareto_sweep_results.json")
    args = p.parse_args()

    base = BrainOperator.load(args.operator)
    caps = [0.50, 0.70, 0.85, 0.95, 0.99]
    top_ks: list[int | None] = [4, 8, 16, 32, 64, None]

    rows = []
    print(f"{'cap':>5s} | {'top_k':>5s} | {'cond(I-A)':>10s} | {'Stim Top1':>9s} | {'Stim Ratio':>10s} | {'Diaschisis':>10s}")
    print("-" * 64)
    for cap in caps:
        for k in top_ks:
            op = base.with_operator(spectral_cap=cap, top_k=k)
            brain = ReferenceBrain(op.operator)
            cond = float(np.linalg.cond(np.eye(op.n_regions) - op.operator))
            stim = evaluate_stimulation_propagation(brain)
            dias = evaluate_virtual_lesion_diaschisis(brain)
            row = {
                "spectral_cap": cap,
                "top_k": k,
                "cond_I_minus_A": cond,
                "stim_top1": stim["top1_accuracy"],
                "stim_top5": stim["top5_accuracy"],
                "stim_ratio": stim["response_ratio"],
                "diaschisis_ratio": dias["diaschisis_specificity_ratio"],
                "diaschisis_win_frac": dias["homolog_gt_remote_fraction"],
            }
            rows.append(row)
            k_str = "dense" if k is None else str(k)
            print(
                f"{cap:5.2f} | {k_str:>5s} | {cond:10.2f} | "
                f"{stim['top1_accuracy']*100:8.1f}% | {stim['response_ratio']:9.2f}x | "
                f"{dias['diaschisis_specificity_ratio']:9.2f}x"
            )

    Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Pareto sweep to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
