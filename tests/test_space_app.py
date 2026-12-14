"""Smoke and contract tests for the interactive Gradio Space engine & UI."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go

SPACE_DIR = Path(__file__).resolve().parent.parent / "space"
if str(SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SPACE_DIR))

from engine import (  # noqa: E402
    MODEL_CATALOG,
    build_connectome_view,
    compute_brain_slices,
    load_parcel_metadata,
    run_hopf_experiment,
    run_lesion_experiment,
    run_stimulation,
)


def test_parcel_metadata_and_models_load() -> None:
    meta = load_parcel_metadata()
    assert len(meta["parcels"]) == 407
    assert len(meta["parcel_choices"]) == 360
    assert len(meta["net_names"]) == 12
    assert "up_ensemble" in MODEL_CATALOG
    assert "hybrid_ensemble" in MODEL_CATALOG


def test_stimulation_outputs_valid_figures_and_mirror() -> None:
    fig_3d, fig_trace, summary_md, top_table = run_stimulation(
        model_key="up_ensemble",
        parcel_label="0: L_V1_ROI (Visual1)",
        regime="linear",
        spectral_cap=0.50,
        top_k=32,
        steps=10,
    )
    assert isinstance(fig_3d, go.Figure)
    assert isinstance(fig_trace, go.Figure)
    assert len(fig_3d.data) >= 2
    assert "Contralateral Mirror" in summary_md
    assert len(top_table) == 12


def test_connectome_view_and_network_matrix() -> None:
    fig_mat, fig_net, stats_md = build_connectome_view(
        model_key="hybrid_ensemble",
        matrix_kind="Operator A (sparse/capped)",
        sort_by="CAB-NP 12 Functional Networks",
    )
    assert isinstance(fig_mat, go.Figure)
    assert isinstance(fig_net, go.Figure)
    assert "Homotopic L–R Top-1 Retrieval" in stats_md


def test_lesion_and_hopf_experiments() -> None:
    fig_les, fig_bar, les_md, les_table = run_lesion_experiment(
        model_key="base",
        lesion_target="Network: Visual1",
        probe_parcel="180: R_V1_ROI (Visual1)",
        steps=10,
    )
    assert isinstance(fig_les, go.Figure)
    assert isinstance(fig_bar, go.Figure)
    assert "Diaschisis" in les_md
    assert len(les_table) == 12

    fig_hopf, fig_wave, hopf_md, hopf_table = run_hopf_experiment(
        model_key="up_ensemble",
        parcel_label="0: L_V1_ROI (Visual1)",
        steps=40,
    )
    assert isinstance(fig_hopf, go.Figure)
    assert isinstance(fig_wave, go.Figure)
    assert "Hopf Oscillatory Summary" in hopf_md
    assert len(hopf_table) == 12


def test_brain_slices_pull_out_and_attached_lines() -> None:
    meta = load_parcel_metadata()
    xyz = meta["centroids"]
    xyz_t, slice_ids, contours, pulled_idx = compute_brain_slices(
        xyz,
        slice_axis="Axial (Z)",
        n_slices=8,
        explode_gap=12.0,
        pull_slice="Slice 4",
        pull_distance=95.0,
    )
    assert pulled_idx == 3
    assert len(contours) >= 6
    pulled_mask = slice_ids == 3
    assert (xyz_t[pulled_mask, 0] - xyz[pulled_mask, 0]).min() > 90.0

    fig_3d, _, _, _ = run_stimulation(
        model_key="up_ensemble",
        parcel_label="0: L_V1_ROI (Visual1)",
        slice_axis="Axial (Z)",
        n_slices=8,
        explode_gap=12.0,
        pull_slice="Slice 4",
        pull_distance=95.0,
    )
    assert any(tr.type == "mesh3d" for tr in fig_3d.data)


def test_gradio_blocks_builds() -> None:
    import app as space_app

    demo = space_app.build_demo()
    assert demo is not None
