"""Interactive simulation & Plotly visualization engine for Universal Brain Sim.

Powers the Gradio Space (both on Hugging Face Spaces and locally from the
GitHub repository) using the exact extracted 407-region connectome operators
and pure-NumPy dynamical specifications from ``universal_brain_sim``.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

# Allow running directly from `space/` or repo root without `pip install -e .`
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
for _candidate in (_REPO_ROOT / "src", _HERE / "src"):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from universal_brain_sim.dynamics import ReferenceBrain  # noqa: E402
from universal_brain_sim.hopf import HopfBrain  # noqa: E402
from universal_brain_sim.operator import BrainOperator, N_GLASSER_CORTEX, N_GLASSER_HEMI  # noqa: E402

MODEL_CATALOG: dict[str, tuple[str, str]] = {
    "up_ensemble": (
        "4-Scale up_proj Ensemble (Best HCP-FC r=+0.159, 36.3x Diaschisis)",
        "universal_brain_up_ensemble_connectome.npz",
    ),
    "hybrid_ensemble": (
        "4-Scale Hybrid Ensemble (Best 89.4% Homo Top-1, 90% Hopf)",
        "universal_brain_ensemble_connectome.npz",
    ),
    "base": (
        "Universal Brain Base (85M, 88.3% Homo Top-1)",
        "universal_brain_base_connectome.npz",
    ),
    "small": (
        "Universal Brain Small (21M, 80.0% Homo Top-1)",
        "universal_brain_small_connectome.npz",
    ),
    "tiny": (
        "Universal Brain Tiny (5.3M, 74.4% Homo Top-1)",
        "universal_brain_tiny_connectome.npz",
    ),
    "xtiny": (
        "Universal Brain XTiny (1.6M, sharpest CAB-NP +0.049)",
        "universal_brain_xtiny_connectome.npz",
    ),
}

MODEL_CHOICES: list[tuple[str, str]] = [(label, key) for key, (label, _) in MODEL_CATALOG.items()]

CABNP_COLORS: dict[str, str] = {
    "Visual1": "#6366f1",
    "Visual2": "#3b82f6",
    "Somatomotor": "#06b6d4",
    "Cingulo-Opercular": "#a855f7",
    "Dorsal-Attention": "#10b981",
    "Language": "#84cc16",
    "Frontoparietal": "#f59e0b",
    "Auditory": "#ec4899",
    "Default": "#ef4444",
    "Posterior-Multimodal": "#14b8a6",
    "Ventral-Multimodal": "#f97316",
    "Orbito-Affective": "#eab308",
    "Subcortex": "#94a3b8",
}

PRESET_PARCELS: dict[str, int] = {
    "Left Primary Visual (L_V1_ROI)": 0,
    "Left Primary Motor (L_4_ROI)": 7,
    "Left Broca's Area 44 (L_44_ROI)": 73,
    "Left DLPFC (L_46_ROI)": 83,
    "Left Default Mode PCC (L_31pd_ROI)": 160,
    "Right Primary Visual (R_V1_ROI)": 180,
}

_BG_PAPER = "#0b1120"
_BG_PLOT = "#0f172a"
_GRID_COLOR = "#1e293b"
_FONT_COLOR = "#e2e8f0"


def resolve_data_dir() -> Path:
    """Locate ``data/`` whether running from repo root or standalone HF Space."""
    for candidate in (_HERE / "data", _REPO_ROOT / "data"):
        if candidate.is_dir() and (candidate / "glasser360_cabnp.json").exists():
            return candidate
    raise FileNotFoundError("Could not locate data/ directory with glasser360_cabnp.json")


@lru_cache(maxsize=1)
def load_parcel_metadata() -> dict[str, Any]:
    """Load Glasser-360 CAB-NP labels, 3D MNI centroids, and network ordering."""
    data_dir = resolve_data_dir()
    cab = json.loads((data_dir / "glasser360_cabnp.json").read_text(encoding="utf-8"))
    cen = json.loads((data_dir / "glasser360_centroids.json").read_text(encoding="utf-8"))
    centroids = np.asarray(cen["centroids"], dtype=np.float64)

    parcels: list[dict[str, Any]] = []
    for i, item in enumerate(cab["parcels"]):
        parcels.append({
            "id": i,
            "name": item.get("glasser_label", f"Glasser_{i}"),
            "hemi": "L" if i < N_GLASSER_HEMI else "R",
            "net": item.get("network", f"Net_{item.get('network_id', 0)}"),
            "net_id": int(item.get("network_id", 0)),
            "xyz": centroids[i],
        })
    for j in range(N_GLASSER_CORTEX, 407):
        parcels.append({
            "id": j,
            "name": f"Subcortex_{j - N_GLASSER_CORTEX}",
            "hemi": "Sub",
            "net": "Subcortex",
            "net_id": 13,
            "xyz": None,
        })

    # Canonical CAB-NP network list (12 cortical networks)
    net_names: list[str] = []
    seen_nets: set[str] = set()
    for p in sorted(parcels[:N_GLASSER_CORTEX], key=lambda x: x["net_id"]):
        if p["net"] not in seen_nets:
            seen_nets.add(p["net"])
            net_names.append(p["net"])

    parcel_choices = [
        f"{p['id']}: {p['name']} ({p['net']})" for p in parcels[:N_GLASSER_CORTEX]
    ]
    return {
        "parcels": parcels,
        "centroids": centroids,
        "net_names": net_names,
        "parcel_choices": parcel_choices,
    }


def parse_parcel_index(label: str | int) -> int:
    """Parse ``'0: L_V1_ROI (Visual1)'`` or integer index into ``0..359``."""
    if isinstance(label, (int, np.integer)):
        idx = int(label)
    else:
        idx = int(str(label).split(":", 1)[0].strip())
    if not (0 <= idx < N_GLASSER_CORTEX):
        raise ValueError(f"Cortical parcel index must be in [0, {N_GLASSER_CORTEX - 1}], got {idx}")
    return idx


@lru_cache(maxsize=8)
def load_base_operator(model_key: str) -> BrainOperator:
    """Load and cache one of the extracted ``.npz`` BrainOperator bundles."""
    if model_key not in MODEL_CATALOG:
        raise ValueError(f"Unknown model key: {model_key!r}")
    _, filename = MODEL_CATALOG[model_key]
    return BrainOperator.load(resolve_data_dir() / filename)


def get_configured_operator(
    model_key: str,
    spectral_cap: float = 0.50,
    top_k: int = 32,
) -> BrainOperator:
    """Return a spectrally-capped, sparse ``BrainOperator`` for the chosen model."""
    base_op = load_base_operator(model_key)
    cap = float(np.clip(spectral_cap, 0.05, 0.95))
    k = int(np.clip(top_k, 2, base_op.n_regions - 1))
    return base_op.with_operator(spectral_cap=cap, top_k=k, signed=True)


def _mirror_index(idx: int) -> int:
    return idx + N_GLASSER_HEMI if idx < N_GLASSER_HEMI else idx - N_GLASSER_HEMI


def _style_3d_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_FONT_COLOR)),
        paper_bgcolor=_BG_PAPER,
        plot_bgcolor=_BG_PAPER,
        font=dict(color=_FONT_COLOR),
        margin=dict(l=0, r=0, t=42, b=0),
        height=560,
        scene=dict(
            bgcolor=_BG_PAPER,
            xaxis=dict(title="X (L ← MNI → R)", showgrid=True, gridcolor=_GRID_COLOR, zeroline=False),
            yaxis=dict(title="Y (Post ← MNI → Ant)", showgrid=True, gridcolor=_GRID_COLOR, zeroline=False),
            zaxis=dict(title="Z (Inf ← MNI → Sup)", showgrid=True, gridcolor=_GRID_COLOR, zeroline=False),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=-1.35, z=0.85)),
        ),
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor=_GRID_COLOR, borderwidth=1),
    )
    return fig


def _style_2d_layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=_FONT_COLOR)),
        paper_bgcolor=_BG_PAPER,
        plot_bgcolor=_BG_PLOT,
        font=dict(color=_FONT_COLOR),
        margin=dict(l=52, r=20, t=42, b=46),
        height=height,
        xaxis=dict(title=x_title, gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
        yaxis=dict(title=y_title, gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor=_GRID_COLOR, borderwidth=1),
    )
    return fig


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull, returning CCW vertices (K, 2)."""
    if len(pts) <= 2:
        return pts
    sorted_pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in sorted_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def compute_brain_slices(
    xyz: np.ndarray,
    *,
    slice_axis: str = "Axial (Z)",
    n_slices: int = 8,
    explode_gap: float = 10.0,
    pull_slice: str | int = "None",
    pull_distance: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int | None]:
    """Partition cortical parcels into anatomical slices, apply slide/pull offsets, and build slice contours."""
    axis_map = {"Axial (Z)": 2, "Coronal (Y)": 1, "Sagittal (X)": 0}
    ax = axis_map.get(slice_axis, 2)
    other_axes = [i for i in (0, 1, 2) if i != ax]

    n_sl = max(2, min(14, int(n_slices)))
    coords = xyz[:, ax]
    c_min, c_max = float(np.min(coords)), float(np.max(coords))
    span = max(c_max - c_min, 1e-6)
    slice_ids = np.clip(np.floor((coords - c_min) / span * n_sl).astype(int), 0, n_sl - 1)

    if pull_slice in (None, "", "None"):
        pulled_idx: int | None = None
    elif isinstance(pull_slice, (int, np.integer)):
        pulled_idx = int(pull_slice) if 0 <= int(pull_slice) < n_sl else None
    else:
        # e.g. "Slice 4" (1-indexed in UI)
        raw = str(pull_slice).replace("Slice", "").strip()
        val = int(raw) - 1
        pulled_idx = val if 0 <= val < n_sl else None

    center_s = (n_sl - 1) / 2.0
    offsets = np.zeros((n_sl, 3), dtype=np.float64)
    for s in range(n_sl):
        offsets[s, ax] = (s - center_s) * float(explode_gap)
    if pulled_idx is not None:
        pull_ax = 1 if ax == 0 else 0  # slide out laterally (+X) for Axial/Coronal, anteriorly (+Y) for Sagittal
        offsets[pulled_idx, pull_ax] += float(pull_distance)

    xyz_t = xyz + offsets[slice_ids]

    contours: list[dict[str, Any]] = []
    for s in range(n_sl):
        mask = slice_ids == s
        if not np.any(mask):
            continue
        pts_3d = xyz_t[mask]
        plane_pos = float(np.mean(pts_3d[:, ax]))
        pts_2d = pts_3d[:, other_axes]
        center_2d = np.mean(pts_2d, axis=0)

        if len(pts_2d) >= 3:
            hull = _convex_hull_2d(pts_2d)
            # Pad outward by 7mm so the slice frame wraps the parcels cleanly
            vecs = hull - center_2d
            norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
            ring_2d = hull + (vecs / norms) * 7.0
        else:
            angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            ring_2d = center_2d + 16.0 * np.column_stack([np.cos(angles), np.sin(angles)])

        ring_3d = np.zeros((len(ring_2d), 3), dtype=np.float64)
        ring_3d[:, ax] = plane_pos
        ring_3d[:, other_axes[0]] = ring_2d[:, 0]
        ring_3d[:, other_axes[1]] = ring_2d[:, 1]

        center_3d = np.zeros(3, dtype=np.float64)
        center_3d[ax] = plane_pos
        center_3d[other_axes[0]] = center_2d[0]
        center_3d[other_axes[1]] = center_2d[1]

        contours.append({
            "slice_idx": s,
            "is_pulled": s == pulled_idx,
            "n_parcels": int(np.sum(mask)),
            "ring": ring_3d,
            "center": center_3d,
        })

    return xyz_t, slice_ids, contours, pulled_idx


def _build_3d_brain_figure(
    values: np.ndarray,
    operator: np.ndarray,
    *,
    title: str,
    highlight_indices: list[int] | None = None,
    mirror_idx: int | None = None,
    edge_source_idx: int | None = None,
    edge_count: int = 32,
    color_mode: str = "Activity",
    colorbar_title: str = "Activity",
    diverging: bool = True,
    slice_axis: str = "Axial (Z)",
    n_slices: int = 8,
    explode_gap: float = 10.0,
    pull_slice: str | int = "None",
    pull_distance: float = 95.0,
    show_slices: bool = True,
) -> go.Figure:
    """Build an interactive 3D MNI cortical connectome + sliceable brain model figure."""
    meta = load_parcel_metadata()
    parcels = meta["parcels"][:N_GLASSER_CORTEX]
    xyz_raw = meta["centroids"]
    xyz, slice_ids, contours, pulled_idx = compute_brain_slices(
        xyz_raw,
        slice_axis=slice_axis,
        n_slices=n_slices,
        explode_gap=explode_gap,
        pull_slice=pull_slice,
        pull_distance=pull_distance,
    )
    vals = np.asarray(values[:N_GLASSER_CORTEX], dtype=np.float64)
    highlights = set(highlight_indices or [])

    fig = go.Figure()

    # 0. Translucent Anatomical Brain Slices (mesh plates + perimeter rings)
    if show_slices:
        for sl in contours:
            ring = sl["ring"]
            center = sl["center"]
            is_pulled = sl["is_pulled"]
            m = len(ring)
            verts = np.vstack([center[None, :], ring])
            i_idx = np.zeros(m, dtype=int)
            j_idx = np.arange(1, m + 1, dtype=int)
            k_idx = np.append(np.arange(2, m + 1, dtype=int), 1)

            fig.add_trace(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=i_idx,
                    j=j_idx,
                    k=k_idx,
                    color="#38bdf8" if is_pulled else "#64748b",
                    opacity=0.22 if is_pulled else 0.08,
                    hoverinfo="skip",
                    showscale=False,
                    name=f"Slice {sl['slice_idx'] + 1} ({sl['n_parcels']} parcels)",
                    showlegend=is_pulled,
                )
            )
            closed_ring = np.vstack([ring, ring[0:1]])
            fig.add_trace(
                go.Scatter3d(
                    x=closed_ring[:, 0],
                    y=closed_ring[:, 1],
                    z=closed_ring[:, 2],
                    mode="lines",
                    line=dict(
                        color="#38bdf8" if is_pulled else "rgba(148, 163, 184, 0.35)",
                        width=4.0 if is_pulled else 1.5,
                    ),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # 1. 3D Connectome Edges (attachment lines stay attached to transformed slice coords xyz!)
    if edge_count > 0:
        op_cort = operator[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX]
        edges: list[tuple[int, int, float]] = []
        seen_pairs: set[tuple[int, int]] = set()

        def _add_edge(u: int, v: int, w: float) -> None:
            pair = (min(u, v), max(u, v))
            if pair not in seen_pairs and abs(w) > 1e-6:
                seen_pairs.add(pair)
                edges.append((u, v, w))

        if edge_source_idx is not None and 0 <= edge_source_idx < N_GLASSER_CORTEX:
            row = op_cort[edge_source_idx]
            for j in np.argsort(np.abs(row))[::-1]:
                if j != edge_source_idx:
                    _add_edge(edge_source_idx, int(j), float(row[j]))
                if len(edges) >= edge_count:
                    break

        # Also show cross-slice attachment lines when a slice is pulled out
        if pulled_idx is not None:
            pulled_nodes = np.where(slice_ids == pulled_idx)[0]
            if len(pulled_nodes) > 0:
                cross_candidates: list[tuple[float, int, int, float]] = []
                for u in pulled_nodes:
                    for v in range(N_GLASSER_CORTEX):
                        if slice_ids[v] != pulled_idx and abs(op_cort[u, v]) > 1e-6:
                            cross_candidates.append((abs(float(op_cort[u, v])), int(u), int(v), float(op_cort[u, v])))
                cross_candidates.sort(reverse=True)
                for _, u, v, w in cross_candidates[: max(16, edge_count // 2)]:
                    _add_edge(u, v, w)

        if not edges:
            iu = np.triu_indices(N_GLASSER_CORTEX, k=1)
            w = op_cort[iu]
            for idx in np.argsort(np.abs(w))[::-1][:edge_count]:
                _add_edge(int(iu[0][idx]), int(iu[1][idx]), float(w[idx]))

        for sign, color, name in (
            (1, "rgba(56, 189, 248, 0.58)", "Excitatory attachment (+)"),
            (-1, "rgba(244, 63, 94, 0.48)", "Inhibitory attachment (-)"),
        ):
            ex, ey, ez = [], [], []
            for u, v, w in edges:
                if (w > 0 and sign > 0) or (w < 0 and sign < 0):
                    ex.extend([xyz[u, 0], xyz[v, 0], None])
                    ey.extend([xyz[u, 1], xyz[v, 1], None])
                    ez.extend([xyz[u, 2], xyz[v, 2], None])
            if ex:
                fig.add_trace(
                    go.Scatter3d(
                        x=ex,
                        y=ey,
                        z=ez,
                        mode="lines",
                        line=dict(color=color, width=3.0),
                        hoverinfo="skip",
                        name=name,
                    )
                )

    # 2. Cortical Parcel Nodes
    hover_text = [
        f"<b>{p['name']}</b> (idx {p['id']}, Slice {slice_ids[i] + 1})<br>"
        f"Hemisphere: {p['hemi']} | Network: {p['net']}<br>"
        f"MNI: ({p['xyz'][0]:.1f}, {p['xyz'][1]:.1f}, {p['xyz'][2]:.1f})<br>"
        f"Value: {vals[i]:+.4f}"
        for i, p in enumerate(parcels)
    ]

    abs_max = max(float(np.max(np.abs(vals))), 1e-6)
    sizes = 5.0 + 11.0 * (np.abs(vals) / abs_max)
    for idx in highlights:
        if 0 <= idx < N_GLASSER_CORTEX:
            sizes[idx] = 15.0
    if mirror_idx is not None and 0 <= mirror_idx < N_GLASSER_CORTEX:
        sizes[mirror_idx] = max(sizes[mirror_idx], 13.0)

    if color_mode == "CAB-NP Network":
        node_colors = [CABNP_COLORS.get(p["net"], "#94a3b8") for p in parcels]
        marker_cfg = dict(
            size=sizes,
            color=node_colors,
            opacity=0.92,
            line=dict(color="#0b1120", width=0.5),
        )
    else:
        if diverging:
            cmin, cmax, colorscale = -abs_max, abs_max, "RdBu_r"
        else:
            cmin, cmax, colorscale = 0.0, max(float(np.max(vals)), 1e-6), "Plasma"
        marker_cfg = dict(
            size=sizes,
            color=vals,
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(title=colorbar_title, thickness=14, len=0.65),
            opacity=0.92,
            line=dict(color="#0b1120", width=0.5),
        )

    fig.add_trace(
        go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers",
            marker=marker_cfg,
            text=hover_text,
            hoverinfo="text",
            name="Glasser-360 Parcels",
        )
    )

    # 3. Highlight stimulated / lesioned targets & contralateral mirror
    if highlights:
        h_list = sorted(i for i in highlights if 0 <= i < N_GLASSER_CORTEX)
        if h_list:
            fig.add_trace(
                go.Scatter3d(
                    x=xyz[h_list, 0],
                    y=xyz[h_list, 1],
                    z=xyz[h_list, 2],
                    mode="markers",
                    marker=dict(size=12, color="#facc15", symbol="diamond", line=dict(color="#000", width=1.5)),
                    text=[f"TARGET: {parcels[i]['name']} ({vals[i]:+.4f})" for i in h_list],
                    hoverinfo="text",
                    name="Target Parcel(s)",
                )
            )
    if mirror_idx is not None and 0 <= mirror_idx < N_GLASSER_CORTEX and mirror_idx not in highlights:
        fig.add_trace(
            go.Scatter3d(
                x=[xyz[mirror_idx, 0]],
                y=[xyz[mirror_idx, 1]],
                z=[xyz[mirror_idx, 2]],
                mode="markers",
                marker=dict(size=10, color="#10b981", symbol="diamond-open", line=dict(color="#10b981", width=2.5)),
                text=[f"CONTRALATERAL MIRROR: {parcels[mirror_idx]['name']} ({vals[mirror_idx]:+.4f})"],
                hoverinfo="text",
                name="Contralateral Mirror",
            )
        )

    return _style_3d_layout(fig, title)


def run_stimulation(
    model_key: str,
    parcel_label: str | int,
    regime: str = "linear",
    leak: float = 0.0,
    spectral_cap: float = 0.50,
    top_k: int = 32,
    steps: int = 20,
    amplitude: float = 1.0,
    edge_count: int = 32,
    color_mode: str = "Activity",
    slice_axis: str = "Axial (Z)",
    n_slices: int = 8,
    explode_gap: float = 10.0,
    pull_slice: str | int = "None",
    pull_distance: float = 95.0,
) -> tuple[go.Figure, go.Figure, str, list[list[Any]]]:
    """Run focal stimulation and build 3D brain, trajectory, summary, and top table."""
    meta = load_parcel_metadata()
    parcels = meta["parcels"]
    idx = parse_parcel_index(parcel_label)
    mirror = _mirror_index(idx)

    op_bundle = get_configured_operator(model_key, spectral_cap=spectral_cap, top_k=top_k)
    eff_leak = 0.0 if regime == "linear" and leak == 0.0 else float(np.clip(leak, 0.0, 0.95))
    brain = ReferenceBrain(
        operator=op_bundle.operator,
        leak=eff_leak,
        nonlinearity=regime,  # type: ignore[arg-type]
    )
    trace = brain.stimulate(idx, amplitude=float(amplitude), steps=int(steps))
    final_state = trace[-1]

    # Contralateral homotopic rank among the opposite hemisphere (0..179 or 180..359)
    opp_start = N_GLASSER_HEMI if idx < N_GLASSER_HEMI else 0
    opp_slice = final_state[opp_start : opp_start + N_GLASSER_HEMI]
    opp_local = mirror - opp_start
    opp_rank = int(np.sum(opp_slice > opp_slice[opp_local])) + 1
    non_mirror_mean = float(np.mean(np.abs(np.delete(opp_slice, opp_local))))
    ratio = abs(float(final_state[mirror])) / max(non_mirror_mean, 1e-12)

    ident = np.eye(op_bundle.n_regions, dtype=np.float64)
    cond_val = float(np.linalg.cond(ident - op_bundle.operator))

    fig_3d = _build_3d_brain_figure(
        final_state,
        op_bundle.operator,
        title=f"3D Connectome Response — Stimulating {parcels[idx]['name']} ({parcels[idx]['net']})",
        highlight_indices=[idx],
        mirror_idx=mirror,
        edge_source_idx=idx,
        edge_count=int(edge_count),
        color_mode=color_mode,
        colorbar_title="Response x(T)",
        diverging=True,
        slice_axis=slice_axis,
        n_slices=int(n_slices),
        explode_gap=float(explode_gap),
        pull_slice=pull_slice,
        pull_distance=float(pull_distance),
    )

    # Time-course trajectory plot
    top_others = [
        int(j)
        for j in np.argsort(np.abs(final_state[:N_GLASSER_CORTEX]))[::-1]
        if j not in (idx, mirror)
    ][:5]
    t_axis = np.arange(trace.shape[0])
    fig_trace = go.Figure()
    fig_trace.add_trace(
        go.Scatter(
            x=t_axis,
            y=trace[:, idx],
            mode="lines+markers",
            name=f"Target: {parcels[idx]['name']}",
            line=dict(color="#facc15", width=3),
        )
    )
    fig_trace.add_trace(
        go.Scatter(
            x=t_axis,
            y=trace[:, mirror],
            mode="lines+markers",
            name=f"Mirror: {parcels[mirror]['name']}",
            line=dict(color="#10b981", width=2.8, dash="dash"),
        )
    )
    palette = ["#38bdf8", "#a855f7", "#f97316", "#ec4899", "#84cc16"]
    for c, j in zip(palette, top_others):
        fig_trace.add_trace(
            go.Scatter(
                x=t_axis,
                y=trace[:, j],
                mode="lines",
                name=f"{parcels[j]['name']} ({parcels[j]['net']})",
                line=dict(color=c, width=1.8),
            )
        )
    _style_2d_layout(fig_trace, "Regional Activation Trajectory x(t)", "Step t", "Activation", height=320)

    summary_md = (
        f"### Focal Stimulation Summary\n"
        f"- **Model:** `{model_key}` (`||A||₂ = {op_bundle.operator_norm:.3f}`, `top_k = {op_bundle.top_k}`, `cond(I - A) = {cond_val:.2f}`)\n"
        f"- **Stimulated Target:** `{parcels[idx]['name']}` ({parcels[idx]['net']}, idx `{idx}`) → final `x = {final_state[idx]:+.4f}`\n"
        f"- **Contralateral Mirror:** `{parcels[mirror]['name']}` (idx `{mirror}`) → **`x = {final_state[mirror]:+.4f}`** | "
        f"Opposite-Hemisphere Rank: **`#{opp_rank} / 180`** | Mirror/Remote Ratio: **`{ratio:.2f}×`**"
    )

    top_idx = np.argsort(np.abs(final_state))[::-1][:12]
    top_table = [
        [
            int(i),
            parcels[i]["name"],
            parcels[i]["hemi"],
            parcels[i]["net"],
            round(float(final_state[i]), 5),
        ]
        for i in top_idx
    ]
    return fig_3d, fig_trace, summary_md, top_table


def build_connectome_view(
    model_key: str,
    matrix_kind: str = "Operator A (sparse/capped)",
    sort_by: str = "CAB-NP 12 Functional Networks",
    spectral_cap: float = 0.50,
    top_k: int = 32,
) -> tuple[go.Figure, go.Figure, str]:
    """Build cortical connectome heatmap, 12x12 CAB-NP network matrix, and live metrics."""
    meta = load_parcel_metadata()
    parcels = meta["parcels"][:N_GLASSER_CORTEX]
    net_names = meta["net_names"]

    op_bundle = get_configured_operator(model_key, spectral_cap=spectral_cap, top_k=top_k)
    brain = ReferenceBrain(operator=op_bundle.operator)

    if matrix_kind == "Raw Gram Similarity":
        mat = op_bundle.similarity[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX].copy()
        np.fill_diagonal(mat, 0.0)
    elif matrix_kind == "Resolvent FC (I - A)^(-1)":
        mat = brain.resolvent_fc()[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX]
    elif matrix_kind == "Steady-State Covariance":
        mat = brain.steady_state_covariance()[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX]
    else:
        mat = op_bundle.operator[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX]

    if sort_by == "CAB-NP 12 Functional Networks":
        order = sorted(range(N_GLASSER_CORTEX), key=lambda i: (parcels[i]["net_id"], i))
    else:
        order = list(range(N_GLASSER_CORTEX))

    sorted_mat = mat[np.ix_(order, order)]
    labels = [f"{parcels[i]['name']} ({parcels[i]['net']})" for i in order]
    vmax = max(float(np.percentile(np.abs(sorted_mat), 99.0)), 1e-4)

    fig_mat = go.Figure(
        data=go.Heatmap(
            z=sorted_mat,
            x=labels,
            y=labels,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=-vmax,
            zmax=vmax,
            colorbar=dict(title="Coupling"),
        )
    )
    _style_2d_layout(fig_mat, f"{matrix_kind} — Sorted by {sort_by}", "Parcel", "Parcel", height=540)
    fig_mat.update_xaxes(showticklabels=False)
    fig_mat.update_yaxes(showticklabels=False, autorange="reversed")

    # 12x12 CAB-NP Network-level mean coupling
    n_nets = len(net_names)
    net_mat = np.zeros((n_nets, n_nets), dtype=np.float64)
    net_indices = [[i for i in range(N_GLASSER_CORTEX) if parcels[i]["net"] == name] for name in net_names]
    for a in range(n_nets):
        for b in range(n_nets):
            block = mat[np.ix_(net_indices[a], net_indices[b])]
            if a == b and block.shape[0] > 1:
                mask = ~np.eye(block.shape[0], dtype=bool)
                net_mat[a, b] = float(np.mean(block[mask]))
            else:
                net_mat[a, b] = float(np.mean(block))

    net_vmax = max(float(np.max(np.abs(net_mat))), 1e-4)
    fig_net = go.Figure(
        data=go.Heatmap(
            z=net_mat,
            x=net_names,
            y=net_names,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=-net_vmax,
            zmax=net_vmax,
            text=np.round(net_mat, 4),
            texttemplate="%{text:.3f}",
            colorbar=dict(title="Mean"),
        )
    )
    _style_2d_layout(fig_net, "12-Network CAB-NP Mean Coupling Block Matrix", "", "", height=540)
    fig_net.update_yaxes(autorange="reversed")
    fig_net.update_xaxes(tickangle=-35)

    # Live metrics on raw similarity
    sim_cort = op_bundle.similarity[:N_GLASSER_CORTEX, :N_GLASSER_CORTEX]
    ll = sim_cort[:N_GLASSER_HEMI, :N_GLASSER_HEMI]
    rr = sim_cort[N_GLASSER_HEMI:, N_GLASSER_HEMI:]
    iu = np.triu_indices(N_GLASSER_HEMI, k=1)
    lr_corr = float(np.corrcoef(ll[iu], rr[iu])[0, 1])

    lr_block = sim_cort[:N_GLASSER_HEMI, N_GLASSER_HEMI:]
    homo_top1 = float(np.mean(np.argmax(lr_block, axis=1) == np.arange(N_GLASSER_HEMI))) * 100.0
    within_vals = [net_mat[k, k] for k in range(n_nets)]
    between_vals = [net_mat[a, b] for a in range(n_nets) for b in range(n_nets) if a != b]
    enrichment = float(np.mean(within_vals) - np.mean(between_vals))

    stats_md = (
        f"### Extracted Connectome Metrics (`{model_key}`)\n"
        f"- **Homotopic L–R Top-1 Retrieval:** **`{homo_top1:.1f}%`** (chance `0.56%`)\n"
        f"- **Intra-hemispheric L–R Connectome Correlation:** **`r = {lr_corr:+.4f}`** (16,110 pairs)\n"
        f"- **CAB-NP Within − Between Network Enrichment ({matrix_kind}):** **`{enrichment:+.4f}`**"
    )
    return fig_mat, fig_net, stats_md


def run_lesion_experiment(
    model_key: str,
    lesion_target: str,
    lesion_mode: str = "both",
    probe_parcel: str | int = "0: L_V1_ROI (Visual1)",
    spectral_cap: float = 0.50,
    top_k: int = 32,
    steps: int = 20,
) -> tuple[go.Figure, go.Figure, str, list[list[Any]]]:
    """Run virtual lesioning and visualize diaschisis (lesioned - baseline)."""
    meta = load_parcel_metadata()
    parcels = meta["parcels"]
    probe_idx = parse_parcel_index(probe_parcel)
    probe_mirror = _mirror_index(probe_idx)

    if lesion_target.startswith("Network: "):
        net_name = lesion_target.split("Network: ", 1)[1].strip()
        lesion_indices = [i for i in range(N_GLASSER_CORTEX) if parcels[i]["net"] == net_name]
        target_desc = f"Network `{net_name}` ({len(lesion_indices)} parcels)"
    else:
        l_idx = parse_parcel_index(lesion_target)
        lesion_indices = [l_idx]
        target_desc = f"`{parcels[l_idx]['name']}` (idx `{l_idx}`)"

    op_bundle = get_configured_operator(model_key, spectral_cap=spectral_cap, top_k=top_k)
    baseline_brain = ReferenceBrain(operator=op_bundle.operator)
    lesioned_brain = baseline_brain.lesion(lesion_indices, mode=lesion_mode)  # type: ignore[arg-type]

    base_final = baseline_brain.stimulate(probe_idx, amplitude=1.0, steps=int(steps))[-1]
    les_final = lesioned_brain.stimulate(probe_idx, amplitude=1.0, steps=int(steps))[-1]
    delta = les_final - base_final

    fig_3d = _build_3d_brain_figure(
        delta,
        lesioned_brain.operator,
        title=f"Virtual Lesion Delta (Lesioned − Baseline) | Lesion: {target_desc}",
        highlight_indices=lesion_indices,
        mirror_idx=probe_mirror,
        edge_source_idx=probe_idx,
        edge_count=24,
        color_mode="Activity",
        colorbar_title="Δx (Diaschisis)",
        diverging=True,
    )

    # Bar comparison for probe, mirror, and top-6 baseline responders
    top_resp = [
        int(j)
        for j in np.argsort(np.abs(base_final[:N_GLASSER_CORTEX]))[::-1]
        if j not in (probe_idx, probe_mirror)
    ][:6]
    show_idx = [probe_idx, probe_mirror] + top_resp
    names = [parcels[i]["name"] for i in show_idx]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(name="Baseline", x=names, y=base_final[show_idx], marker_color="#38bdf8"))
    fig_bar.add_trace(go.Bar(name="Post-Lesion", x=names, y=les_final[show_idx], marker_color="#f43f5e"))
    _style_2d_layout(fig_bar, "Baseline vs Post-Lesion Regional Response", "Parcel", "Activation", height=320)
    fig_bar.update_layout(barmode="group")

    mirror_drop = abs(float(delta[probe_mirror]))
    remote_mask = np.ones(N_GLASSER_CORTEX, dtype=bool)
    remote_mask[probe_idx] = False
    remote_mask[probe_mirror] = False
    for li in lesion_indices:
        remote_mask[li] = False
    remote_drop = float(np.mean(np.abs(delta[:N_GLASSER_CORTEX][remote_mask])))
    diaschisis_ratio = mirror_drop / max(remote_drop, 1e-12)

    lesion_md = (
        f"### Virtual Lesion & Diaschisis Summary\n"
        f"- **Lesioned Target:** {target_desc} (`mode = {lesion_mode}`)\n"
        f"- **Stimulation Probe:** `{parcels[probe_idx]['name']}` → Mirror `{parcels[probe_mirror]['name']}`\n"
        f"- **Mirror |Δx|:** `{mirror_drop:.4f}` vs **Remote Cortex Mean |Δx|:** `{remote_drop:.5f}` (**`{diaschisis_ratio:.2f}×` specificity**)"
    )

    top_delta = np.argsort(np.abs(delta))[::-1][:12]
    lesion_table = [
        [
            int(i),
            parcels[i]["name"],
            parcels[i]["hemi"],
            parcels[i]["net"],
            round(float(base_final[i]), 5),
            round(float(les_final[i]), 5),
            round(float(delta[i]), 5),
        ]
        for i in top_delta
    ]
    return fig_3d, fig_bar, lesion_md, lesion_table


def run_hopf_experiment(
    model_key: str,
    parcel_label: str | int,
    freq_hz: float = 10.0,
    mu: float = -0.5,
    coupling_gain: float = 0.50,
    amplitude: float = 1.0,
    steps: int = 120,
    spectral_cap: float = 0.50,
    top_k: int = 32,
) -> tuple[go.Figure, go.Figure, str, list[list[Any]]]:
    """Run coupled Stuart-Landau / Hopf oscillatory dynamics on the extracted connectome."""
    meta = load_parcel_metadata()
    parcels = meta["parcels"]
    idx = parse_parcel_index(parcel_label)
    mirror = _mirror_index(idx)

    op_bundle = get_configured_operator(model_key, spectral_cap=spectral_cap, top_k=top_k)
    hopf = HopfBrain(
        operator=op_bundle.operator,
        freq_hz=float(freq_hz),
        mu=float(mu),
        coupling_gain=float(coupling_gain),
        dt=0.005,
    )
    n_steps = int(steps)
    t_vec = np.arange(n_steps, dtype=np.float64) * hopf.dt
    drive = np.zeros((n_steps, hopf.n_regions, 2), dtype=np.float64)
    drive[:, idx, 0] = float(amplitude) * np.cos(2.0 * np.pi * float(freq_hz) * t_vec)
    drive[:, idx, 1] = float(amplitude) * np.sin(2.0 * np.pi * float(freq_hz) * t_vec)
    trace = hopf.trace(drive)  # (n_steps+1, N, 2)
    tail = trace[-min(40, n_steps) :, :, :]
    amps = np.sqrt(np.mean(tail[:, :, 0] ** 2 + tail[:, :, 1] ** 2, axis=0))

    opp_start = N_GLASSER_HEMI if idx < N_GLASSER_HEMI else 0
    opp_amps = amps[opp_start : opp_start + N_GLASSER_HEMI]
    opp_local = mirror - opp_start
    opp_rank = int(np.sum(opp_amps > opp_amps[opp_local])) + 1
    remote_mean = float(np.mean(np.delete(opp_amps, opp_local)))
    ratio = float(amps[mirror]) / max(remote_mean, 1e-12)

    fig_3d = _build_3d_brain_figure(
        amps,
        op_bundle.operator,
        title=f"{freq_hz:.1f} Hz Hopf Oscillation Amplitude |z| — Driving {parcels[idx]['name']}",
        highlight_indices=[idx],
        mirror_idx=mirror,
        edge_source_idx=idx,
        edge_count=28,
        color_mode="Activity",
        colorbar_title="Amplitude |z|",
        diverging=False,
    )

    t_ms = np.arange(trace.shape[0]) * (hopf.dt * 1000.0)
    top_others = [
        int(j)
        for j in np.argsort(amps[:N_GLASSER_CORTEX])[::-1]
        if j not in (idx, mirror)
    ][:3]

    fig_wave = go.Figure()
    fig_wave.add_trace(
        go.Scatter(
            x=t_ms,
            y=trace[:, idx, 0],
            mode="lines",
            name=f"Re(z) Target: {parcels[idx]['name']}",
            line=dict(color="#facc15", width=2.5),
        )
    )
    fig_wave.add_trace(
        go.Scatter(
            x=t_ms,
            y=trace[:, mirror, 0],
            mode="lines",
            name=f"Re(z) Mirror: {parcels[mirror]['name']}",
            line=dict(color="#10b981", width=2.4, dash="dash"),
        )
    )
    for c, j in zip(["#38bdf8", "#a855f7", "#f97316"], top_others):
        fig_wave.add_trace(
            go.Scatter(
                x=t_ms,
                y=trace[:, j, 0],
                mode="lines",
                name=f"Re(z) {parcels[j]['name']}",
                line=dict(color=c, width=1.6),
            )
        )
    _style_2d_layout(fig_wave, f"Oscillatory Phase Waveforms Re(z(t)) @ {freq_hz:.1f} Hz", "Time (ms)", "Re(z)", height=320)

    hopf_md = (
        f"### Hopf Oscillatory Summary (`{freq_hz:.1f} Hz`, `μ = {mu:+.2f}`, `g = {coupling_gain:.2f}`)\n"
        f"- **Driving Target:** `{parcels[idx]['name']}` (`|z| = {amps[idx]:.4f}`)\n"
        f"- **Contralateral Mirror:** `{parcels[mirror]['name']}` → **`|z| = {amps[mirror]:.4f}`** | "
        f"Opposite-Hemisphere Rank: **`#{opp_rank} / 180`** | Mirror/Remote Ratio: **`{ratio:.2f}×`**"
    )

    top_idx = np.argsort(amps)[::-1][:12]
    hopf_table = [
        [
            int(i),
            parcels[i]["name"],
            parcels[i]["hemi"],
            parcels[i]["net"],
            round(float(amps[i]), 5),
        ]
        for i in top_idx
    ]
    return fig_3d, fig_wave, hopf_md, hopf_table
