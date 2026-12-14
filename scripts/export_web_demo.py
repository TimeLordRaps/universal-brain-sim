"""Export compact sparse connectome JSON (<300 KB) for 100% client-side GitHub Pages demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from universal_brain_sim.operator import BrainOperator


def _upper_edges(mat: np.ndarray) -> list[list]:
    iu = np.triu_indices(mat.shape[0], k=1)
    vals = mat[iu]
    nz = np.abs(vals) > 1e-7
    rows = iu[0][nz]
    cols = iu[1][nz]
    w = vals[nz]
    return [[int(r), int(c), round(float(v), 5)] for r, c, v in zip(rows, cols, w)]


def main() -> int:
    cab = json.loads(Path("data/glasser360_cabnp.json").read_text(encoding="utf-8"))
    centroids_data = json.loads(Path("data/glasser360_centroids.json").read_text(encoding="utf-8"))
    centroids = centroids_data["centroids"]

    parcels = []
    for i, item in enumerate(cab["parcels"]):
        parcels.append({
            "id": i,
            "name": item.get("glasser_label", f"Glasser_{i}"),
            "hemi": "L" if i < 180 else "R",
            "net": item.get("network", f"Net_{item.get('network_id', 0)}"),
            "xyz": [round(float(x), 1) for x in centroids[i]],
        })
    for j in range(360, 407):
        parcels.append({
            "id": j,
            "name": f"Subcortex_{j - 360}",
            "hemi": "Sub",
            "net": "Subcortex",
            "xyz": None,
        })

    up_ens = BrainOperator.load("data/universal_brain_up_ensemble_connectome.npz").with_operator(
        spectral_cap=0.50, top_k=32
    )
    ens = BrainOperator.load("data/universal_brain_ensemble_connectome.npz").with_operator(
        spectral_cap=0.50, top_k=32
    )
    base = BrainOperator.load("data/universal_brain_base_connectome.npz").with_operator(
        spectral_cap=0.50, top_k=32
    )

    payload = {
        "n_regions": 407,
        "spectral_cap": 0.50,
        "top_k": 32,
        "parcels": parcels,
        "models": {
            "up_ensemble": _upper_edges(up_ens.operator),
            "hybrid_ensemble": _upper_edges(ens.operator),
            "base": _upper_edges(base.operator),
        },
    }
    out = Path("docs/connectome_data.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
