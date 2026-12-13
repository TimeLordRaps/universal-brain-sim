"""Scale sweep across facebook/universal-brain-{xtiny,tiny,small,base}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from universal_brain_sim.extract import extract_brain_operator
from universal_brain_sim.validation import summarize_operator

SIZES = ("xtiny", "tiny", "small", "base")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cabnp", default="data/glasser360_cabnp.json")
    p.add_argument("--out", default="scale_sweep_results.json")
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()

    cab = json.loads(Path(args.cabnp).read_text(encoding="utf-8"))
    nets = np.array([item["network_id"] for item in cab["parcels"]])
    iu = np.triu_indices(360, k=1)
    same_net = nets[:, None] == nets[None, :]
    same_hemi = np.zeros((360, 360), dtype=bool)
    same_hemi[:180, :180] = True
    same_hemi[180:, 180:] = True
    in_mask = (same_net & same_hemi)[iu]
    out_mask = ((~same_net) & same_hemi)[iu]

    results: dict[str, dict] = {}
    for size in SIZES:
        model_id = f"facebook/universal-brain-{size}"
        op = extract_brain_operator(model_id, mode="off_diag", spectral_cap=0.85)
        op.save(Path(args.data_dir) / f"universal_brain_{size}_connectome.npz")

        s_dense = summarize_operator(op)
        s_k16 = summarize_operator(op.with_operator(top_k=16))
        s_k32 = summarize_operator(op.with_operator(top_k=32))

        sim360 = op.similarity[:360, :360]
        vals = sim360[iu]
        cab_in = float(vals[in_mask].mean())
        cab_out = float(vals[out_mask].mean())
        mod_gap = s_dense.get("modality_clustering", {}).get("separation_gap")

        row = {
            "model_id": model_id,
            "homo_top1": s_dense["homotopic_similarity"]["top1_accuracy"],
            "homo_med_rank": s_dense["homotopic_similarity"]["median_rank"],
            "lr_connectome_r": s_dense["hemispheric_connectome"]["pearson_r"],
            "lr_ci95": [
                s_dense["hemispheric_connectome"]["ci95_low"],
                s_dense["hemispheric_connectome"]["ci95_high"],
            ],
            "cabnp_within_hemi": cab_in,
            "cabnp_between_hemi": cab_out,
            "cabnp_enrichment": cab_in - cab_out,
            "stim_top1_dense": s_dense["stimulation_propagation"]["top1_accuracy"],
            "stim_top1_k16": s_k16["stimulation_propagation"]["top1_accuracy"],
            "stim_top1_k32": s_k32["stimulation_propagation"]["top1_accuracy"],
            "diaschisis_k16": s_k16["virtual_lesion_diaschisis"]["diaschisis_specificity_ratio"],
            "modality_gap": mod_gap,
        }
        results[size] = row
        print(
            f"{size:6s} | homo={row['homo_top1']*100:5.1f}% | "
            f"L-R r={row['lr_connectome_r']:+.4f} | "
            f"CAB-NP +{row['cabnp_enrichment']:.4f} | "
            f"stim_k16={row['stim_top1_k16']*100:5.1f}% | "
            f"stim_k32={row['stim_top1_k32']*100:5.1f}% | "
            f"dias_k16={row['diaschisis_k16']:.2f}x | "
            f"mod_gap={mod_gap:+.3f}"
        )

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved scale sweep to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
