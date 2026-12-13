"""Generate publication figures from the verified JSON benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    scale = json.loads((root / "scale_sweep_results.json").read_text(encoding="utf-8"))
    pareto = json.loads((root / "pareto_sweep_results.json").read_text(encoding="utf-8"))
    val = json.loads((root / "validation_universal_brain.json").read_text(encoding="utf-8"))
    emp = json.loads((root / "empirical_hcp_benchmark.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    # --- Figure 1: 4-Scale Scaling Law (fine parcel specificity vs coarse network/rank) ---
    sizes = ["xtiny", "tiny", "small", "base"]
    params_m = [1.6, 5.3, 21.0, 85.0]
    eff_ranks = [24.59, 31.15, 40.94, 55.86]
    homo_top1 = [scale[s]["homo_top1"] * 100.0 for s in sizes]
    stim_k16 = [scale[s]["stim_top1_k16"] * 100.0 for s in sizes]
    hcp_r = [emp["hcp_fc"][s]["all_pairs"]["r"] for s in sizes]
    cab_enr = [scale[s]["cabnp_enrichment"] for s in sizes]
    mod_gap = [scale[s]["modality_gap"] for s in sizes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    x = np.arange(len(sizes))
    ax1.plot(x, homo_top1, "o-", lw=2, color="#2563eb", label="Homotopic Top-1 (%)")
    ax1.plot(x, stim_k16, "s--", lw=2, color="#0f766e", label="Stimulation Top-1, k=16 (%)")
    ax1.set_xticks(x, [f"{s}\n({p}M)" for s, p in zip(sizes, params_m)])
    ax1.set_ylabel("Retrieval Accuracy (%)")
    ax1.set_ylim(20, 100)
    ax1.set_title("A. Parcel Specificity Scales Up")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, hcp_r, "^:", lw=2, color="#dc2626", label="HCP-FC Pearson r")
    ax1_r.set_ylabel("HCP-FC Pearson r", color="#dc2626")
    ax1_r.set_ylim(0.06, 0.16)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8, frameon=False)

    ax2.plot(x, eff_ranks, "o-", lw=2, color="#7c3aed", label="Effective Rank (/64)")
    ax2.set_xticks(x, [f"{s}\n({p}M)" for s, p in zip(sizes, params_m)])
    ax2.set_ylabel("Mean Effective Rank (/64)", color="#7c3aed")
    ax2.set_ylim(15, 64)
    ax2.set_title("B. Bottleneck Rank vs Coarse Clustering")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, cab_enr, "s--", lw=2, color="#d97706", label="CAB-NP Enrichment")
    ax2_r.plot(x, [g * 0.1 for g in mod_gap], "^:", lw=2, color="#059669", label="0.1 x Modality Gap")
    ax2_r.set_ylabel("Coarse Enrichment / 0.1x Gap")
    ax2_r.set_ylim(0.0, 0.065)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_scaling_law.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Spectral-Cap x Sparsity Pareto Sweep ---
    caps = [0.50, 0.70, 0.85, 0.95, 0.99]
    top_ks = [4, 8, 16, 32, 64, None]
    mat_stim = np.zeros((len(caps), len(top_ks)))
    mat_cond = np.zeros((len(caps), len(top_ks)))
    for r in pareto:
        ci = caps.index(r["spectral_cap"])
        ki = top_ks.index(r["top_k"])
        mat_stim[ci, ki] = r["stim_top1"] * 100.0
        mat_cond[ci, ki] = r["cond_I_minus_A"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ki, k in enumerate(top_ks):
        lbl = "dense" if k is None else f"k={k}"
        ax1.plot(caps, mat_stim[:, ki], "o-", lw=1.8, label=lbl)
    ax1.set_xlabel("Spectral Cap ||A||_2")
    ax1.set_ylabel("Focal Stimulation Top-1 (%)")
    ax1.set_title("A. Stimulation Accuracy vs Gain Cap")
    ax1.set_ylim(0, 100)
    ax1.legend(ncol=2, fontsize=8, frameon=False)

    for ki, k in enumerate([4, 16, 32, None]):
        idx = top_ks.index(k)
        lbl = "dense" if k is None else f"k={k}"
        ax2.semilogy(caps, mat_cond[:, idx], "s-", lw=1.8, label=lbl)
    ax2.set_xlabel("Spectral Cap ||A||_2")
    ax2.set_ylabel("Resolvent Condition Number cond(I - A)")
    ax2.set_title("B. Resolvent Conditioning")
    ax2.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_pareto_sweep.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Real Operator vs Negative Controls ---
    arms = [
        ("real_sparse_k32", "Real (k=32)"),
        ("real_sparse_k16", "Real (k=16)"),
        ("real_dense", "Real (dense)"),
        ("control_size_only", "Size-only"),
        ("control_shuffled", "Shuffled"),
        ("control_random", "Random"),
    ]
    labels = [a[1] for a in arms]
    homo_vals = [val["arms"][a[0]]["homotopic_similarity"]["top1_accuracy"] * 100.0 for a in arms]
    stim_vals = [val["arms"][a[0]]["stimulation_propagation"]["top1_accuracy"] * 100.0 for a in arms]

    emp_arms = ["base", "control_size_only", "control_shuffled", "control_random"]
    emp_labels = ["Real\n(base)", "Size-only", "Shuffled", "Random"]
    emp_raw = [emp["hcp_fc"][k]["all_pairs"]["r"] for k in emp_arms]
    emp_part = [emp["hcp_fc"][k]["distance_partial_r"] for k in emp_arms]
    emp_60 = [emp["hcp_fc"][k]["long_range_60mm_r"] for k in emp_arms]

    hopf = json.loads((root / "hopf_benchmark_results.json").read_text(encoding="utf-8"))
    h_arms = ["real_cap050_k32", "control_shuffled", "control_random"]
    h_labels = ["Real\n(k=32)", "Shuffled", "Random"]
    h_ratios = [hopf["arms"][k]["amp_ratio"] for k in h_arms]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.5))
    x1 = np.arange(len(arms))
    w = 0.36
    ax1.bar(x1 - w / 2, homo_vals, w, color="#2563eb", label="Homotopic Top-1")
    ax1.bar(x1 + w / 2, stim_vals, w, color="#0f766e", label="Stimulation Top-1")
    ax1.set_xticks(x1, labels, rotation=22, ha="right", fontsize=7.5)
    ax1.set_ylabel("Top-1 Retrieval (%)")
    ax1.set_title("A. Connectome & Linear Stim")
    ax1.legend(fontsize=7.5, frameon=False)

    x2 = np.arange(len(emp_arms))
    w2 = 0.25
    ax2.bar(x2 - w2, emp_raw, w2, color="#2563eb", label="Raw HCP-FC")
    ax2.bar(x2, emp_part, w2, color="#7c3aed", label="Dist-Partial")
    ax2.bar(x2 + w2, emp_60, w2, color="#059669", label="Long >60 mm")
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.set_xticks(x2, emp_labels, fontsize=8)
    ax2.set_ylabel("Pearson r vs HCP S1200 FC")
    ax2.set_title("B. Empirical HCP-FC (64,620 pairs)")
    ax2.legend(fontsize=7.5, frameon=False)

    x3 = np.arange(len(h_arms))
    ax3.bar(x3, h_ratios, color=["#2563eb", "#9ca3af", "#9ca3af"], width=0.5)
    ax3.axhline(1.0, color="black", lw=0.8, ls="--")
    ax3.set_xticks(x3, h_labels, fontsize=8.5)
    ax3.set_ylabel("Homotopic / Non-Homo Amplitude Ratio")
    ax3.set_title("C. Hopf 10 Hz Alpha Stimulation")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_controls_and_hcp.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Generated 3 figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
