"""Refined multi-scale & up_proj-metric connectome extraction and benchmark.

Extracts:
  1. ``data/universal_brain_up_ensemble_connectome.npz``:
     Weighted 4-scale (xtiny=0.15, tiny=0.20, small=0.25, base=0.40) operator
     projected through each checkpoint's ``input_proj.module.up.weight`` metric.
  2. ``data/universal_brain_ensemble_connectome.npz``:
     50/50 hybrid of weighted 4-scale raw off-diag Gram and ``up_proj``-metric Gram.

Benchmarks both (plus ``base`` and ``resolvent_fc`` / ``steady_state_covariance``)
under fail-closed trace gates, 500-bootstrap HCP S1200 FC, distance-partialed
HCP FC, CAB-NP modularity, focal stimulation, virtual lesion diaschisis, and
10 Hz Hopf oscillatory stimulation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from universal_brain_sim import (
    BrainOperator,
    HopfBrain,
    ReferenceBrain,
    evaluate_cabnp_network_modularity,
    evaluate_hemispheric_connectome_symmetry,
    evaluate_homotopic_symmetry,
    evaluate_stimulation_propagation,
    evaluate_virtual_lesion_diaschisis,
    extract_multiscale_operator,
    verify_hopf_replay,
    verify_torch_replay,
)
from scripts.empirical_hcp_benchmark import (
    evaluate_against_hcp_fc,
    load_centroids,
    load_hcp_fc,
)
from scripts.hopf_benchmark import eval_hopf_alpha_stimulation


def _eval_hopf(op: BrainOperator) -> dict:
    op_k32 = op.with_operator(spectral_cap=0.50, top_k=32)
    hb = HopfBrain(op_k32.operator, freq_hz=10.0, mu=-0.5, coupling_gain=0.4, dt=0.005)
    rng = np.random.default_rng(0)
    probes = [rng.normal(0.0, 0.5, size=(16, op.n_regions, 2)) for _ in range(3)]
    gate = verify_hopf_replay(hb, probes)
    res = eval_hopf_alpha_stimulation(op_k32)
    return {"hopf_trace_gate": gate, **res}


def main() -> int:
    fc = load_hcp_fc()
    centroids, _ = load_centroids()
    dist = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    cab = json.loads(Path("data/glasser360_cabnp.json").read_text(encoding="utf-8"))
    nets = np.array([x["network_id"] for x in cab["parcels"]], dtype=np.int64)

    up_ens = extract_multiscale_operator(
        use_up_proj=True,
        hybrid_raw_and_up=False,
        spectral_cap=0.85,
    )
    up_ens.save("data/universal_brain_up_ensemble_connectome.npz")

    hyb_ens = extract_multiscale_operator(
        use_up_proj=True,
        hybrid_raw_and_up=True,
        spectral_cap=0.85,
    )
    hyb_ens.save("data/universal_brain_ensemble_connectome.npz")

    base = BrainOperator.load("data/universal_brain_base_connectome.npz")

    rng = np.random.default_rng(0)
    probes = [rng.normal(0.0, 1.0, size=hyb_ens.n_regions) for _ in range(4)]
    gates = {
        "linear": verify_torch_replay(ReferenceBrain(hyb_ens.operator, leak=0.0, nonlinearity="linear"), probes, steps=20),
        "tanh_leaky": verify_torch_replay(ReferenceBrain(hyb_ens.operator, leak=0.5, nonlinearity="tanh"), probes, steps=20),
        "hill_leaky": verify_torch_replay(ReferenceBrain(hyb_ens.operator, leak=0.5, nonlinearity="hill", hill_scale=1.0), probes, steps=20),
    }

    arms = {}
    for name, op in [
        ("base_off_diag", base),
        ("up_ensemble_4scale", up_ens),
        ("hybrid_ensemble_4scale", hyb_ens),
    ]:
        op_k32 = op.with_operator(spectral_cap=0.50, top_k=32)
        brain_k32 = ReferenceBrain(op_k32.operator)
        res_fc = brain_k32.resolvent_fc(zero_diagonal=True)
        cov_fc = brain_k32.steady_state_covariance(correlation=True, zero_diagonal=True)

        arms[name] = {
            "homotopic_symmetry": evaluate_homotopic_symmetry(op.similarity),
            "hemispheric_connectome": evaluate_hemispheric_connectome_symmetry(op.similarity),
            "cabnp_modularity": evaluate_cabnp_network_modularity(op.similarity, nets),
            "hcp_fc_similarity": evaluate_against_hcp_fc(op.similarity, fc, nets, dist_matrix=dist, n_boot=500, seed=0),
            "hcp_fc_resolvent_k32_c0.5": evaluate_against_hcp_fc(res_fc, fc, nets, dist_matrix=dist, n_boot=500, seed=0),
            "hcp_fc_steady_cov_k32_c0.5": evaluate_against_hcp_fc(cov_fc, fc, nets, dist_matrix=dist, n_boot=500, seed=0),
            "stimulation_k32_c0.5": evaluate_stimulation_propagation(brain_k32),
            "diaschisis_k32_c0.5": evaluate_virtual_lesion_diaschisis(brain_k32),
            "hopf_k32_c0.5": _eval_hopf(op),
        }

    report = {
        "ensemble_trace_gates": gates,
        "arms": arms,
    }
    Path("refined_benchmark_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Refined Multi-Scale & up_proj Benchmark ===")
    for name, a in arms.items():
        h = a["homotopic_symmetry"]["top1_accuracy"] * 100
        lr = a["hemispheric_connectome"]["pearson_r"]
        cab_e = a["cabnp_modularity"]["enrichment"]
        hcp = a["hcp_fc_similarity"]["all_pairs"]["r"]
        hcp_p = a["hcp_fc_similarity"]["distance_partial_r"]
        res_p = a["hcp_fc_resolvent_k32_c0.5"]["distance_partial_r"]
        dl = a["diaschisis_k32_c0.5"]["diaschisis_specificity_ratio"]
        hp = a["hopf_k32_c0.5"]["amp_ratio"]
        print(
            f"  {name:24s} | Homo={h:5.1f}% | L-R={lr:.4f} | CAB={cab_e:+.4f} | "
            f"HCP={hcp:+.4f} (part={hcp_p:+.4f}, res_part={res_p:+.4f}) | "
            f"Diasch={dl:.2f}x | Hopf={hp:.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
