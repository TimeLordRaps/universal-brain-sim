"""Empirical HCP S1200 resting-state FC, network-TMS, and runtime benchmark.

Compares zero-SGD extracted Universal Brain connectomes (xtiny..base) and
negative controls (size-only, shuffled, random) against the measured HCP S1200
group-average resting-state functional connectivity matrix (360 Glasser
parcels, 64,620 pairs) from ColeLab/ColeAnticevicNetPartition.

Also benchmarks:
  - 12x12 Cole-Anticevic network-level FC correlation
  - Network-level virtual TMS (stimulating all parcels in one functional
    network and measuring on-network vs off-network fixed-point response)
  - CPU execution latency per simulation vs full checkpoint forward pass
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from universal_brain_sim.controls import (
    random_operator,
    shuffled_operator,
    size_only_operator,
)
from universal_brain_sim.dynamics import ReferenceBrain
from universal_brain_sim.operator import BrainOperator


def load_hcp_fc(
    fc_sorted_csv: str | Path = "data/hcp_cabnp_meanFC_sorted.csv",
    order_txt: str | Path = "data/cortex_community_order.txt",
) -> np.ndarray:
    """Load the 360x360 empirical HCP FC matrix in canonical Glasser order."""
    fc_sorted = np.loadtxt(fc_sorted_csv, delimiter=",", dtype=np.float64)
    order = np.loadtxt(order_txt, dtype=int) - 1
    fc = np.zeros_like(fc_sorted)
    fc[np.ix_(order, order)] = fc_sorted
    return 0.5 * (fc + fc.T)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _bootstrap_corr(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    r = _pearson(a, b)
    rng = np.random.default_rng(seed)
    n = a.size
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[k] = _pearson(a[idx], b[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"r": r, "ci95_low": float(lo), "ci95_high": float(hi)}


def load_centroids(
    centroids_json: str | Path = "data/glasser360_centroids.json",
) -> tuple[np.ndarray, np.ndarray]:
    """Load 3D MNI centroids ``(360, 3)`` and vertex counts ``(360,)``."""
    data = json.loads(Path(centroids_json).read_text(encoding="utf-8"))
    return (
        np.asarray(data["centroids"], dtype=np.float64),
        np.asarray(data["vertex_counts"], dtype=np.float64),
    )


def _partial_corr(x: np.ndarray, y: np.ndarray, covs: list[np.ndarray]) -> float:
    design = np.column_stack([np.ones(x.size, dtype=np.float64), *covs])
    bx, *_ = np.linalg.lstsq(design, x, rcond=None)
    by, *_ = np.linalg.lstsq(design, y, rcond=None)
    return _pearson(x - design @ bx, y - design @ by)


def evaluate_against_hcp_fc(
    sim_or_op: np.ndarray,
    fc: np.ndarray,
    nets: np.ndarray,
    dist_matrix: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    m = np.asarray(sim_or_op, dtype=np.float64)[:360, :360]
    iu = np.triu_indices(360, k=1)

    non_homo = np.ones((360, 360), dtype=bool)
    for i in range(180):
        non_homo[i, i + 180] = False
        non_homo[i + 180, i] = False
    nh = non_homo[iu]

    same_hemi = np.zeros((360, 360), dtype=bool)
    same_hemi[:180, :180] = True
    same_hemi[180:, 180:] = True
    sh = same_hemi[iu]

    all_res = _bootstrap_corr(m[iu], fc[iu], n_boot=n_boot, seed=seed)
    nh_res = _bootstrap_corr(m[iu][nh], fc[iu][nh], n_boot=n_boot, seed=seed)
    intra_res = _bootstrap_corr(m[iu][sh], fc[iu][sh], n_boot=n_boot, seed=seed)

    # 12x12 Cole-Anticevic network-level mean matrix (66 off-diagonal pairs)
    net_ids = sorted(set(int(x) for x in nets))
    n_nets = len(net_ids)
    m_net = np.zeros((n_nets, n_nets), dtype=np.float64)
    fc_net = np.zeros((n_nets, n_nets), dtype=np.float64)
    for a_i, na in enumerate(net_ids):
        ma = nets == na
        for b_i, nb in enumerate(net_ids):
            mb = nets == nb
            sub_m = m[np.ix_(ma, mb)]
            sub_fc = fc[np.ix_(ma, mb)]
            if a_i == b_i and sub_m.shape[0] > 1:
                off = ~np.eye(sub_m.shape[0], dtype=bool)
                m_net[a_i, b_i] = float(sub_m[off].mean())
                fc_net[a_i, b_i] = float(sub_fc[off].mean())
            else:
                m_net[a_i, b_i] = float(sub_m.mean())
                fc_net[a_i, b_i] = float(sub_fc.mean())
    iu_n = np.triu_indices(n_nets, k=1)
    net_all_r = _pearson(m_net[np.triu_indices(n_nets, k=0)], fc_net[np.triu_indices(n_nets, k=0)])
    net_off_r = _pearson(m_net[iu_n], fc_net[iu_n])

    out = {
        "all_pairs": all_res,
        "non_homotopic": nh_res,
        "intra_hemispheric": intra_res,
        "network_12x12_all_r": net_all_r,
        "network_12x12_offdiag_r": net_off_r,
    }
    if dist_matrix is not None:
        d_vec = dist_matrix[:360, :360][iu]
        covs = [d_vec, 1.0 / np.maximum(d_vec, 1.0), np.log(np.maximum(d_vec, 1.0))]
        long60 = d_vec > 60.0
        long90 = d_vec > 90.0
        out["distance_partial_r"] = _partial_corr(m[iu], fc[iu], covs)
        out["long_range_60mm_r"] = _pearson(m[iu][long60], fc[iu][long60])
        out["long_range_90mm_r"] = _pearson(m[iu][long90], fc[iu][long90])
    return out


def evaluate_network_tms(
    brain: ReferenceBrain,
    nets: np.ndarray,
    net_names: dict[int, str],
) -> dict:
    """Simulate virtual TMS of each functional network and measure on- vs off-network spread."""
    per_net = {}
    ratios = []
    for nid in sorted(net_names):
        targets = np.where(nets == nid)[0]
        drive = np.zeros(brain.n_regions, dtype=np.float64)
        drive[targets] = 1.0
        resp = brain.fixed_point(drive)[:360] - drive[:360]  # indirect network spread only
        on_mask = nets == nid
        on_mean = float(np.mean(resp[on_mask]))
        off_mean = float(np.mean(resp[~on_mask]))
        ratio = float(on_mean / max(abs(off_mean), 1e-12))
        ratios.append(ratio)
        per_net[net_names[nid]] = {
            "n_parcels": int(targets.size),
            "on_network_spread": on_mean,
            "off_network_spread": off_mean,
            "specificity_ratio": ratio,
        }
    return {
        "mean_specificity_ratio": float(np.mean(ratios)),
        "networks": per_net,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="empirical_hcp_benchmark.json")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    fc = load_hcp_fc(
        data_dir / "hcp_cabnp_meanFC_sorted.csv",
        data_dir / "cortex_community_order.txt",
    )
    cab = json.loads((data_dir / "glasser360_cabnp.json").read_text(encoding="utf-8"))
    nets = np.array([item["network_id"] for item in cab["parcels"]], dtype=np.int64)
    net_names = {item["network_id"]: item["network"] for item in cab["parcels"]}
    centroids, vcounts = load_centroids(data_dir / "glasser360_centroids.json")
    dist_matrix = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)

    results: dict[str, object] = {"hcp_fc": {}}
    base_op = BrainOperator.load(data_dir / "universal_brain_base_connectome.npz")
    results["parcel_norm_vs_vertex_count_r"] = _pearson(base_op.parcel_norms[:360], vcounts)

    arms: dict[str, BrainOperator] = {
        "xtiny": BrainOperator.load(data_dir / "universal_brain_xtiny_connectome.npz"),
        "tiny": BrainOperator.load(data_dir / "universal_brain_tiny_connectome.npz"),
        "small": BrainOperator.load(data_dir / "universal_brain_small_connectome.npz"),
        "base": base_op,
        "control_size_only": size_only_operator(base_op),
        "control_shuffled": shuffled_operator(base_op, seed=0),
        "control_random": random_operator(base_op, seed=0),
    }

    print(
        f"{'Arm':18s} | {'All r [95% CI]':25s} | {'DistPart r':>10s} | "
        f"{'>60mm r':>8s} | {'>90mm r':>8s} | {'Net12 r':>7s}"
    )
    print("-" * 88)
    for name, bundle in arms.items():
        res = evaluate_against_hcp_fc(bundle.similarity, fc, nets, dist_matrix=dist_matrix)
        results["hcp_fc"][name] = res
        a = res["all_pairs"]
        print(
            f"{name:18s} | {a['r']:+.4f} [{a['ci95_low']:+.4f},{a['ci95_high']:+.4f}] | "
            f"{res['distance_partial_r']:+10.4f} | {res['long_range_60mm_r']:+8.4f} | "
            f"{res['long_range_90mm_r']:+8.4f} | {res['network_12x12_offdiag_r']:+7.4f}"
        )

    # Virtual network-TMS on operating point (cap=0.50, top_k=32) vs shuffled
    op_best = base_op.with_operator(spectral_cap=0.50, top_k=32)
    op_shuf = shuffled_operator(op_best, seed=0)
    tms_real = evaluate_network_tms(ReferenceBrain(op_best.operator), nets, net_names)
    tms_shuf = evaluate_network_tms(ReferenceBrain(op_shuf.operator), nets, net_names)
    results["network_tms_real_cap050_k32"] = tms_real
    results["network_tms_shuffled"] = tms_shuf
    print(
        f"\nNetwork-TMS indirect spread specificity: real={tms_real['mean_specificity_ratio']:.2f}x "
        f"vs shuffled={tms_shuf['mean_specificity_ratio']:.2f}x"
    )

    # CPU runtime benchmark: 20-step simulation per perturbation
    brain = ReferenceBrain(op_best.operator)
    u = np.zeros(op_best.n_regions, dtype=np.float64)
    u[0] = 1.0
    t0 = time.perf_counter()
    for _ in range(200):
        brain.trace(u, steps=20)
    ms_per_sim = (time.perf_counter() - t0) * 1000.0 / 200.0
    results["cpu_ms_per_20step_sim"] = ms_per_sim
    print(f"CPU simulation latency (20 steps, 407 regions): {ms_per_sim:.3f} ms/perturbation")

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved empirical benchmark to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
