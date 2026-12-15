"""Validate Universal Brain v2: full 12-layer directed Jacobian, state conditioning, and cross-modal EEG->fMRI probing."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from empirical_hcp_benchmark import evaluate_against_hcp_fc, load_centroids, load_hcp_fc
from universal_brain_sim import (
    BrainOperator,
    ReferenceBrain,
    UniversalBrainEncoder,
    build_directed_operator,
    evaluate_cabnp_network_modularity,
    evaluate_hemispheric_connectome_symmetry,
    evaluate_homotopic_symmetry,
    extract_directed_jacobian,
    probe_crossmodal_coupling,
    verify_encoder_replay,
    verify_torch_replay,
)


def _standard_1020_mni() -> dict[str, list[float]]:
    """Representative 19-channel 10-20 EEG scalp positions (MNI mm)."""
    return {
        "Fp1": [-21.5, 70.2, -0.1], "Fp2": [28.4, 69.1, -0.4],
        "F7": [-54.8, 33.6, -2.8],  "F3": [-35.5, 49.4, 32.4],
        "Fz": [0.6, 40.9, 53.9],    "F4": [40.2, 47.6, 32.1],
        "F8": [56.6, 30.8, -4.1],   "T3": [-70.2, -21.3, -10.7],
        "C3": [-52.2, -16.4, 57.8], "Cz": [0.8, -14.7, 73.9],
        "C4": [54.1, -18.0, 57.5],  "T4": [71.9, -25.2, -8.2],
        "T5": [-61.5, -65.3, 1.1],  "P3": [-39.5, -76.3, 47.4],
        "Pz": [0.7, -69.3, 56.9],   "P4": [36.8, -74.9, 49.2],
        "T6": [59.3, -67.6, 3.8],   "O1": [-26.8, -100.2, 12.8],
        "O2": [24.1, -100.5, 14.1],
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    centroids_mm, _ = load_centroids(ROOT / "data/glasser360_centroids.json")
    fc = load_hcp_fc(
        ROOT / "data/hcp_cabnp_meanFC_sorted.csv",
        ROOT / "data/cortex_community_order.txt",
    )
    cabnp = json.loads((ROOT / "data/glasser360_cabnp.json").read_text(encoding="utf-8"))
    nets = np.array([item["network_id"] for item in cabnp["parcels"]], dtype=np.int64)
    dist_mat = np.linalg.norm(centroids_mm[:, None, :] - centroids_mm[None, :, :], axis=-1)

    t0 = time.perf_counter()
    enc = UniversalBrainEncoder.from_pretrained(
        "facebook/universal-brain-base", dtype=torch.float32, device=device
    )
    print(f"Loaded UniversalBrainEncoder(base) in {time.perf_counter() - t0:.2f}s", flush=True)

    # 1. Fail-closed encoder trace gate (PyTorch vs pure-NumPy reference) on 12-layer trunk
    rng = np.random.default_rng(0)
    probe_toks = rng.normal(scale=0.5, size=(1, 16, enc.dim))
    gate_enc = verify_encoder_replay(enc, probe_toks, rel_tol=1e-3, corr_tol=0.9999)
    print(f"Encoder trace gate: PASS (rel={gate_enc['max_relative_error']:.3e}, corr={gate_enc['min_correlation']:.8f})", flush=True)

    # 2. Extract directed Jacobian at resting baseline x0=0, plus Visual1 (net 1) & Somatomotor (net 3) states
    x_rest = np.zeros(360, dtype=np.float64)
    x_vis = np.where(nets == 1, 2.0, 0.0).astype(np.float64)
    x_mot = np.where(nets == 3, 2.0, 0.0).astype(np.float64)

    t1 = time.perf_counter()
    j_rest, gains_rest = extract_directed_jacobian(enc, x_rest, centroids_mm=centroids_mm, eps=1e-2, batch_size=32)
    print(f"Extracted resting 360x360 directed Jacobian in {time.perf_counter() - t1:.2f}s", flush=True)
    j_vis, _ = extract_directed_jacobian(enc, x_vis, centroids_mm=centroids_mm, eps=1e-2, batch_size=32)
    j_mot, _ = extract_directed_jacobian(enc, x_mot, centroids_mm=centroids_mm, eps=1e-2, batch_size=32)

    asym_rest = float(np.linalg.norm(j_rest - j_rest.T) / max(np.linalg.norm(j_rest), 1e-12))
    state_div_vis_rest = float(np.linalg.norm(j_vis - j_rest) / max(np.linalg.norm(j_rest), 1e-12))
    state_div_vis_mot = float(np.linalg.norm(j_vis - j_mot) / max(np.linalg.norm(j_rest), 1e-12))
    print(
        f"Asymmetry ||J-J^T||/||J||={asym_rest:.4f} | "
        f"State div (vis-rest)={state_div_vis_rest:.4f}, (vis-mot)={state_div_vis_mot:.4f}",
        flush=True,
    )

    # 2b. SVD1 no-space trunk Jacobian (pure weight-driven 12-layer routing without MNI proximity dominance)
    from safetensors import safe_open
    from universal_brain_sim.extract import resolve_checkpoint_path

    st_path = resolve_checkpoint_path("facebook/universal-brain-base")
    if st_path.is_dir():
        st_path = st_path / "model.safetensors"
    with safe_open(str(st_path), framework="np") as f:
        w_full = f.get_tensor("tokenizers.fmri.input_proj.module.weight")[:360]
    v1_list = []
    for i in range(360):
        _, s, vt = np.linalg.svd(w_full[i], full_matrices=False)
        sgn = 1.0 if np.dot(w_full[i].mean(axis=0), vt[0]) >= 0 else -1.0
        v1_list.append(sgn * s[0] * vt[0])
    enc_svd = UniversalBrainEncoder.from_pretrained(
        "facebook/universal-brain-base", dtype=torch.float32, device=device
    )
    with torch.no_grad():
        enc_svd.fmri_parcel_mean_w[:360].copy_(
            torch.as_tensor(np.stack(v1_list), dtype=torch.float32, device=device)
        )
    j_svd_nospace, _ = extract_directed_jacobian(
        enc_svd, x_rest, centroids_mm=None, eps=1e-2, batch_size=32
    )
    asym_svd = float(np.linalg.norm(j_svd_nospace - j_svd_nospace.T) / max(np.linalg.norm(j_svd_nospace), 1e-12))

    # 3. Compile directed operator A_dir (top_k=32, cap=0.50) and verify fail-closed CompiledBrain replay
    op_dir = build_directed_operator(j_svd_nospace, spectral_cap=0.50, top_k=32, signed=True)
    ref_dir = ReferenceBrain(op_dir, nonlinearity="linear", leak=0.0)
    gate_dyn = verify_torch_replay(
        ref_dir, [rng.normal(size=(360,)) for _ in range(3)], dtype=torch.float64
    )
    print(f"Directed CompiledBrain gate (svd1_nospace): PASS (rel={gate_dyn['max_relative_error']:.3e}, asym={asym_svd:.4f})", flush=True)

    # Hybrid v1 (64-D subspace up_ensemble) + v2 (12-layer directed svd1_nospace Jacobian)
    up_op = BrainOperator.load(ROOT / "data/universal_brain_up_ensemble_connectome.npz")
    op_v1_360 = build_directed_operator(up_op.similarity[:360, :360], spectral_cap=0.50, top_k=32, signed=True)
    # Normalize J_svd_nospace scale to match similarity scale before blending
    j_normed = j_svd_nospace / max(float(np.std(j_svd_nospace)), 1e-12) * float(np.std(up_op.similarity[:360, :360]))
    op_hybrid_dir = build_directed_operator(
        0.70 * up_op.similarity[:360, :360] + 0.30 * j_normed,
        spectral_cap=0.50,
        top_k=32,
        signed=True,
    )
    ref_hybrid_dir = ReferenceBrain(op_hybrid_dir, nonlinearity="linear", leak=0.0)
    gate_hyb = verify_torch_replay(
        ref_hybrid_dir, [rng.normal(size=(360,)) for _ in range(3)], dtype=torch.float64
    )
    asym_hyb = float(np.linalg.norm(op_hybrid_dir - op_hybrid_dir.T) / max(np.linalg.norm(op_hybrid_dir), 1e-12))
    print(f"Hybrid Directed CompiledBrain gate: PASS (rel={gate_hyb['max_relative_error']:.3e}, asym={asym_hyb:.4f})", flush=True)

    # 4. Evaluate neuroanatomical & HCP-FC fidelity across all trunk & hybrid arms
    j_sym = 0.5 * (j_rest + j_rest.T)
    resolvent_dir = ref_dir.resolvent_fc()
    resolvent_hyb = ref_hybrid_dir.resolvent_fc()
    results_arms = {}
    for label, mat in [
        ("jacobian_mean_space_raw", j_rest),
        ("jacobian_svd1_nospace_raw", j_svd_nospace),
        ("jacobian_svd1_nospace_resolvent", resolvent_dir),
        ("hybrid_v1_plus_trunk_directed", op_hybrid_dir),
        ("hybrid_v1_plus_trunk_resolvent", resolvent_hyb),
    ]:
        mat_s = 0.5 * (mat + mat.T)
        homo = evaluate_homotopic_symmetry(mat)
        lr = evaluate_hemispheric_connectome_symmetry(mat, n_boot=300)
        cab = evaluate_cabnp_network_modularity(mat_s, nets, n_boot=300)
        hcp = evaluate_against_hcp_fc(mat_s, fc, nets, dist_matrix=dist_mat, n_boot=300)
        results_arms[label] = {
            "homo_top1": homo["top1_accuracy"],
            "homo_med_rank": homo["median_rank"],
            "lr_r": lr["pearson_r"],
            "cabnp_enrichment": cab["enrichment"],
            "cabnp_ci95": [cab["ci95_low"], cab["ci95_high"]],
            "hcp_all_r": hcp["all_pairs"]["r"],
            "hcp_all_ci95": [hcp["all_pairs"]["ci95_low"], hcp["all_pairs"]["ci95_high"]],
            "hcp_distance_partial_r": hcp["distance_partial_r"],
            "hcp_long60_r": hcp["long_range_60mm_r"],
        }
        print(
            f"  [{label}] HomoTop1={homo['top1_accuracy']*100:.1f}% (med {homo['median_rank']}) | "
            f"L-R r={lr['pearson_r']:+.4f} | CAB-NP={cab['enrichment']:+.4f} | "
            f"HCP r={hcp['all_pairs']['r']:+.4f} (partial={hcp['distance_partial_r']:+.4f})",
            flush=True,
        )

    # 5. Cross-modal EEG -> fMRI probing through shared 12-layer TitanTransformer
    eeg_map = _standard_1020_mni()
    eeg_names = list(eeg_map.keys())
    eeg_coords = np.asarray([eeg_map[k] for k in eeg_names], dtype=np.float64)
    coup_eeg = probe_crossmodal_coupling(
        enc, eeg_coords, centroids_mm, modality="eeg", eps=0.25
    )  # (360, 19)
    d_eeg_fmri = np.linalg.norm(centroids_mm[:, None, :] - eeg_coords[None, :, :], axis=-1)
    # Does cross-modal EEG->fMRI coupling correlate with inverse spatial distance (nearest cortex)?
    inv_d = 1.0 / np.maximum(d_eeg_fmri, 10.0)
    r_abs_invd = float(np.corrcoef(np.abs(coup_eeg).ravel(), inv_d.ravel())[0, 1])
    # Top-1 nearest cortical parcel vs top-coupled parcel distance comparison
    rand_mean_dist = float(d_eeg_fmri.mean())
    top5_dists = []
    for s_idx in range(len(eeg_names)):
        top5 = np.argsort(np.abs(coup_eeg[:, s_idx]))[-5:]
        top5_dists.append(float(d_eeg_fmri[top5, s_idx].mean()))
    top5_mean_dist = float(np.mean(top5_dists))
    print(
        f"Cross-modal EEG->fMRI (19x360): corr(|coup|, 1/d)={r_abs_invd:+.4f} | "
        f"top5-coupled mean dist={top5_mean_dist:.1f}mm vs random {rand_mean_dist:.1f}mm",
        flush=True,
    )

    # Save compact bundle + JSON report
    np.savez_compressed(
        ROOT / "data/universal_brain_base_directed_jacobian.npz",
        jacobian_rest=j_rest.astype(np.float32),
        jacobian_visual=j_vis.astype(np.float32),
        jacobian_motor=j_mot.astype(np.float32),
        jacobian_svd1_nospace=j_svd_nospace.astype(np.float32),
        operator_directed=op_dir.astype(np.float64),
        operator_hybrid_directed=op_hybrid_dir.astype(np.float64),
        eeg_to_fmri=coup_eeg.astype(np.float32),
        eeg_names=np.asarray(eeg_names),
    )

    summary = {
        "model": "facebook/universal-brain-base",
        "device": device,
        "encoder_trace_gate": gate_enc,
        "directed_compiled_brain_gate": gate_dyn,
        "hybrid_directed_compiled_brain_gate": gate_hyb,
        "asymmetry_frobenius_ratio_mean_space": asym_rest,
        "asymmetry_frobenius_ratio_svd1_nospace": asym_svd,
        "asymmetry_frobenius_ratio_hybrid": asym_hyb,
        "state_conditioning": {
            "visual_vs_rest_rel_frobenius": state_div_vis_rest,
            "visual_vs_motor_rel_frobenius": state_div_vis_mot,
        },
        "arms": results_arms,
        "crossmodal_eeg_to_fmri": {
            "n_sensors": len(eeg_names),
            "n_parcels": 360,
            "corr_abs_coupling_vs_inv_dist": r_abs_invd,
            "top5_coupled_mean_dist_mm": top5_mean_dist,
            "random_baseline_mean_dist_mm": rand_mean_dist,
        },
    }
    out_json = ROOT / "directed_trunk_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
