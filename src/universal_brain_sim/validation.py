"""Quantitative neuroanatomy and perturbation validation for Universal Brain Sim.

Evaluates extracted brain connectome operators against structural/functional
neuroanatomical invariants and negative controls:
  1. Glasser-360 homotopic L/R retrieval (180 Left vs 180 Right cortical parcels).
  2. Intra-hemispheric L-L vs R-R connectome Pearson correlation (16,110 pairs)
     with paired bootstrap 95% confidence interval.
  3. Modality embedding biophysical clustering (electrophysiology vs hemodynamics).
  4. Focal stimulation homotopic transfer (simulating TMS/DBS of region i and
     measuring fixed-point propagation to contralateral homolog i + 180).
  5. Virtual lesion diaschisis (silencing region i and measuring network-wide
     shift under contralateral stimulation vs controls).
"""

from __future__ import annotations

import numpy as np

from .dynamics import ReferenceBrain
from .operator import (
    MODALITY_NAMES,
    N_GLASSER_CORTEX,
    N_GLASSER_HEMI,
    BrainOperator,
    centered_cosine_matrix,
)


def evaluate_homotopic_symmetry(
    matrix: np.ndarray,
    n_hemi: int = N_GLASSER_HEMI,
) -> dict:
    """Measure Left-Right homotopic retrieval on a cortical matrix ``(>= 2*n_hemi, >= 2*n_hemi)``."""
    m = np.asarray(matrix, dtype=np.float64)
    n_ctx = 2 * n_hemi
    if m.shape[0] < n_ctx or m.shape[1] < n_ctx:
        raise ValueError(f"Matrix shape {m.shape} smaller than cortical size {n_ctx}")

    sub = m[:n_ctx, :n_ctx].copy()
    np.fill_diagonal(sub, np.nan)

    homo_lr = np.diag(sub[:n_hemi, n_hemi:n_ctx])
    homo_rl = np.diag(sub[n_hemi:n_ctx, :n_hemi])
    homo_all = np.concatenate([homo_lr, homo_rl])

    off_mean = float(np.nanmean(sub))
    off_std = float(np.nanstd(sub))
    homo_mean = float(np.mean(homo_all))
    z_score = float((homo_mean - off_mean) / max(off_std, 1e-12))

    # Retrieval rank of contralateral homolog i+n_hemi among all n_hemi right parcels
    ranks_lr = [
        int(np.sum(sub[i, n_hemi:n_ctx] > sub[i, n_hemi + i])) + 1
        for i in range(n_hemi)
    ]
    ranks_arr = np.asarray(ranks_lr, dtype=np.int64)
    return {
        "n_hemi": int(n_hemi),
        "homotopic_mean": homo_mean,
        "off_diag_mean": off_mean,
        "off_diag_std": off_std,
        "z_score": z_score,
        "median_rank": float(np.median(ranks_arr)),
        "mean_rank": float(np.mean(ranks_arr)),
        "top1_accuracy": float(np.mean(ranks_arr == 1)),
        "top5_accuracy": float(np.mean(ranks_arr <= 5)),
        "top10_accuracy": float(np.mean(ranks_arr <= 10)),
        "chance_top1": 1.0 / n_hemi,
    }


def evaluate_hemispheric_connectome_symmetry(
    matrix: np.ndarray,
    n_hemi: int = N_GLASSER_HEMI,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Pearson correlation between L-L and R-R intra-hemispheric connectomes."""
    m = np.asarray(matrix, dtype=np.float64)
    n_ctx = 2 * n_hemi
    if m.shape[0] < n_ctx or m.shape[1] < n_ctx:
        raise ValueError(f"Matrix shape {m.shape} smaller than cortical size {n_ctx}")

    iu = np.triu_indices(n_hemi, k=1)
    ll = m[:n_hemi, :n_hemi][iu]
    rr = m[n_hemi:n_ctx, n_hemi:n_ctx][iu]

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) == 0.0 or np.std(b) == 0.0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    r = _pearson(ll, rr)
    rng = np.random.default_rng(seed)
    boot_rs = np.empty(n_boot, dtype=np.float64)
    n_pairs = ll.size
    for b in range(n_boot):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        boot_rs[b] = _pearson(ll[idx], rr[idx])
    ci_lo, ci_hi = np.percentile(boot_rs, [2.5, 97.5])
    return {
        "n_pairs": int(n_pairs),
        "pearson_r": r,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
    }


def evaluate_modality_clustering(modality_embeddings: np.ndarray) -> dict:
    """Audit whether modality embeddings separate electrophysiology from hemodynamics."""
    m = np.asarray(modality_embeddings, dtype=np.float64)
    if m.shape[0] != len(MODALITY_NAMES):
        raise ValueError(
            f"Expected {len(MODALITY_NAMES)} modality embeddings, got {m.shape[0]}"
        )
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    unit = m / np.maximum(norms, 1e-12)
    cos = unit @ unit.T
    # Indices: 0=eeg, 1=meg, 2=ieeg (electrophysiology); 3=fmri, 4=fnirs (hemodynamics)
    ephys_pairs = [(0, 1), (0, 2), (1, 2)]
    hemo_pairs = [(3, 4)]
    cross_pairs = [(i, j) for i in (0, 1, 2) for j in (3, 4)]

    ephys_mean = float(np.mean([cos[i, j] for i, j in ephys_pairs]))
    hemo_mean = float(np.mean([cos[i, j] for i, j in hemo_pairs]))
    cross_mean = float(np.mean([cos[i, j] for i, j in cross_pairs]))
    within_mean = float(np.mean([cos[i, j] for i, j in ephys_pairs + hemo_pairs]))
    return {
        "modalities": list(MODALITY_NAMES),
        "cosine_matrix": cos.tolist(),
        "electrophysiology_mean_cos": ephys_mean,
        "hemodynamic_mean_cos": hemo_mean,
        "within_physics_mean_cos": within_mean,
        "cross_physics_mean_cos": cross_mean,
        "separation_gap": within_mean - cross_mean,
    }


def evaluate_stimulation_propagation(
    brain: ReferenceBrain,
    n_hemi: int = N_GLASSER_HEMI,
    steps: int = 32,
) -> dict:
    """Stimulate each left cortical parcel i and measure fixed-point transfer to R homolog."""
    n_ctx = 2 * n_hemi
    if brain.n_regions < n_ctx:
        raise ValueError(f"Brain has {brain.n_regions} regions, need >= {n_ctx}")

    # Linear regime can compute all 180 responses in one exact solve (I - A)^{-1}[:, :n_hemi]
    if brain.nonlinearity == "linear":
        ident = np.eye(brain.n_regions, dtype=np.float64)
        drives = ident[:, :n_hemi]  # (N, n_hemi)
        responses = np.linalg.solve(ident - brain.operator, drives).T  # (n_hemi, N)
    else:
        responses = np.stack(
            [brain.stimulate(i, amplitude=1.0, steps=steps)[-1] for i in range(n_hemi)],
            axis=0,
        )

    right_resp = responses[:, n_hemi:n_ctx]  # (n_hemi, n_hemi)
    homo_resp = np.diag(right_resp)
    mask = ~np.eye(n_hemi, dtype=bool)
    non_homo_resp = right_resp[mask]

    ranks = [
        int(np.sum(right_resp[i] > right_resp[i, i])) + 1
        for i in range(n_hemi)
    ]
    ranks_arr = np.asarray(ranks, dtype=np.int64)
    return {
        "homotopic_response_mean": float(np.mean(homo_resp)),
        "non_homotopic_response_mean": float(np.mean(non_homo_resp)),
        "response_ratio": float(
            np.mean(homo_resp) / max(abs(float(np.mean(non_homo_resp))), 1e-12)
        ),
        "median_rank": float(np.median(ranks_arr)),
        "top1_accuracy": float(np.mean(ranks_arr == 1)),
        "top5_accuracy": float(np.mean(ranks_arr <= 5)),
        "top10_accuracy": float(np.mean(ranks_arr <= 10)),
    }


def evaluate_virtual_lesion_diaschisis(
    brain: ReferenceBrain,
    sample_regions: list[int] | None = None,
    n_hemi: int = N_GLASSER_HEMI,
) -> dict:
    """Measure contralateral diaschisis when lesioning left parcel i and stimulating i+180.

    When left region ``i`` is lesioned and its right-hemisphere homolog ``i + 180``
    is stimulated, how much does the rest of the brain's response shift compared to
    lesioning a non-homologous region?
    """
    if sample_regions is None:
        sample_regions = list(range(0, n_hemi, 9))  # 20 evenly spaced cortical parcels

    homolog_shifts = []
    remote_shifts = []
    for i in sample_regions:
        stim_r = i + n_hemi
        u = np.zeros(brain.n_regions, dtype=np.float64)
        u[stim_r] = 1.0
        base = brain.fixed_point(u)

        lesioned_homo = brain.lesion(i).fixed_point(u)
        # Exclude the lesioned node itself from downstream diaschisis norm
        diff_homo = np.abs(lesioned_homo - base)
        diff_homo[i] = 0.0
        homolog_shifts.append(float(np.linalg.norm(diff_homo)))

        remote_idx = (i + n_hemi // 2) % n_hemi
        lesioned_rem = brain.lesion(remote_idx).fixed_point(u)
        diff_rem = np.abs(lesioned_rem - base)
        diff_rem[remote_idx] = 0.0
        remote_shifts.append(float(np.linalg.norm(diff_rem)))

    homo_mean = float(np.mean(homolog_shifts))
    rem_mean = float(np.mean(remote_shifts))
    return {
        "n_lesions_tested": len(sample_regions),
        "homologous_diaschisis_l2": homo_mean,
        "remote_lesion_diaschisis_l2": rem_mean,
        "diaschisis_specificity_ratio": float(homo_mean / max(rem_mean, 1e-12)),
        "homolog_gt_remote_fraction": float(
            np.mean(np.asarray(homolog_shifts) > np.asarray(remote_shifts))
        ),
    }


def evaluate_cabnp_network_modularity(
    matrix: np.ndarray,
    network_ids: np.ndarray,
    n_hemi: int = N_GLASSER_HEMI,
    n_boot: int = 500,
    seed: int = 0,
) -> dict:
    """Measure within-network vs between-network enrichment on Cole-Anticevic 12 networks.

    Evaluates **intra-hemispheric pairs only** (L-L and R-R) so contralateral
    homotopic symmetry cannot artificially inflate network modularity.
    """
    n_ctx = 2 * n_hemi
    m = np.asarray(matrix, dtype=np.float64)[:n_ctx, :n_ctx]
    nets = np.asarray(network_ids, dtype=np.int64).ravel()
    if nets.shape != (n_ctx,):
        raise ValueError(f"network_ids must have length {n_ctx}, got {nets.shape}")

    iu = np.triu_indices(n_ctx, k=1)
    same_net = nets[:, None] == nets[None, :]
    same_hemi = np.zeros((n_ctx, n_ctx), dtype=bool)
    same_hemi[:n_hemi, :n_hemi] = True
    same_hemi[n_hemi:, n_hemi:] = True

    vals = m[iu]
    in_mask = (same_net & same_hemi)[iu]
    out_mask = ((~same_net) & same_hemi)[iu]

    in_vals = vals[in_mask]
    out_vals = vals[out_mask]
    within_mean = float(np.mean(in_vals))
    between_mean = float(np.mean(out_vals))
    enrichment = within_mean - between_mean

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_in = in_vals[rng.integers(0, in_vals.size, size=in_vals.size)]
        s_out = out_vals[rng.integers(0, out_vals.size, size=out_vals.size)]
        boot_diffs[b] = float(np.mean(s_in) - np.mean(s_out))
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "n_within_pairs": int(in_vals.size),
        "n_between_pairs": int(out_vals.size),
        "within_network_mean": within_mean,
        "between_network_mean": between_mean,
        "enrichment": enrichment,
        "relative_gain": float(enrichment / max(abs(between_mean), 1e-12)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
    }


def summarize_operator(brain_op: BrainOperator) -> dict:
    """Run the full neuroanatomy + dynamics validation suite for one ``BrainOperator``."""
    brain = ReferenceBrain(brain_op.operator)
    out = {
        "source_model": brain_op.source_model,
        "mode": brain_op.mode,
        "n_regions": brain_op.n_regions,
        "spectral_norm": brain_op.operator_norm,
        "top_k": brain_op.top_k,
        "homotopic_similarity": evaluate_homotopic_symmetry(brain_op.similarity),
        "hemispheric_connectome": evaluate_hemispheric_connectome_symmetry(
            brain_op.similarity
        ),
        "stimulation_propagation": evaluate_stimulation_propagation(brain),
        "virtual_lesion_diaschisis": evaluate_virtual_lesion_diaschisis(brain),
    }
    if brain_op.modality_embeddings is not None:
        out["modality_clustering"] = evaluate_modality_clustering(
            brain_op.modality_embeddings
        )
    return out
