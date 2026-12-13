"""Run the full CPU validation suite on the extracted Universal Brain operator.

Runs:
  1. Fail-closed trace gates (linear, tanh, Hill-saturated CompiledBrain vs NumPy spec)
  2. Real operator (dense + top-k=16 + top-k=32) vs negative controls
     (size-only, shuffled, random) on:
     - Glasser-360 homotopic L/R retrieval
     - Intra-hemispheric L-L vs R-R connectome Pearson r (16,110 pairs + 95% CI)
     - Modality embedding biophysical clustering
     - Focal stimulation homotopic propagation
     - Virtual lesion diaschisis specificity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from universal_brain_sim import (
    BrainOperator,
    ReferenceBrain,
    evaluate_cabnp_network_modularity,
    random_operator,
    shuffled_operator,
    size_only_operator,
    summarize_operator,
    verify_torch_replay,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--operator",
        default="data/universal_brain_base_connectome.npz",
        help="Path to extracted BrainOperator .npz file.",
    )
    p.add_argument(
        "--cabnp",
        default="data/glasser360_cabnp.json",
        help="Optional path to Cole-Anticevic Glasser-360 network labels JSON.",
    )
    p.add_argument(
        "--out",
        default="validation_universal_brain.json",
        help="Output JSON report path.",
    )
    args = p.parse_args()

    op = BrainOperator.load(args.operator)
    cabnp_path = Path(args.cabnp)
    cabnp_nets = None
    if cabnp_path.is_file():
        cab_data = json.loads(cabnp_path.read_text(encoding="utf-8"))
        cabnp_nets = np.array([item["network_id"] for item in cab_data["parcels"]], dtype=np.int64)
    rng = np.random.default_rng(0)
    probes = [rng.normal(0.0, 1.0, size=op.n_regions) for _ in range(4)]

    # Fail-closed trace gates across all dynamical regimes before scoring any biology
    gates = {
        "linear": verify_torch_replay(
            ReferenceBrain(op.operator, leak=0.0, nonlinearity="linear"),
            probes,
            steps=20,
        ),
        "tanh_leaky": verify_torch_replay(
            ReferenceBrain(op.operator, leak=0.5, nonlinearity="tanh"),
            probes,
            steps=20,
        ),
        "hill_leaky": verify_torch_replay(
            ReferenceBrain(op.operator, leak=0.5, nonlinearity="hill", hill_scale=1.0),
            probes,
            steps=20,
        ),
    }

    arm_bundles = {
        "real_dense": op,
        "real_sparse_k16": op.with_operator(top_k=16),
        "real_sparse_k32": op.with_operator(top_k=32),
        "control_size_only": size_only_operator(op),
        "control_shuffled": shuffled_operator(op, seed=0),
        "control_random": random_operator(op, seed=0),
    }
    arms = {}
    for name, bundle in arm_bundles.items():
        summary = summarize_operator(bundle)
        if cabnp_nets is not None:
            summary["cabnp_modularity"] = evaluate_cabnp_network_modularity(
                bundle.similarity, cabnp_nets
            )
        arms[name] = summary

    report = {
        "operator_file": str(args.operator),
        "source_model": op.source_model,
        "trace_gates": gates,
        "arms": arms,
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Trace Gates (fail-closed) ===")
    for name, g in gates.items():
        print(
            f"  {name:14s}: PASS  max_rel_err={g['max_relative_error']:.3e}  "
            f"min_corr={g['min_correlation']:.12f}"
        )

    print("\n=== Connectome & Perturbation Validation ===")
    hdr = f"{'Arm':20s} | {'Homo Top1':>9s} | {'MedRk':>5s} | {'L-R r':>7s} | {'Stim Top1':>9s} | {'Diaschisis':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for name, a in arms.items():
        h = a["homotopic_similarity"]
        lr = a["hemispheric_connectome"]
        st = a["stimulation_propagation"]
        dl = a["virtual_lesion_diaschisis"]
        print(
            f"{name:20s} | {h['top1_accuracy']*100:8.1f}% | {h['median_rank']:5.1f} | "
            f"{lr['pearson_r']:+7.4f} | {st['top1_accuracy']*100:8.1f}% | "
            f"{dl['diaschisis_specificity_ratio']:9.2f}x"
        )
    print(f"\nSaved full results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
