"""Gradio Space UI for Universal Brain Sim — 3D Connectome & Perturbation Lab."""

from __future__ import annotations

import gradio as gr

from engine import (
    MODEL_CHOICES,
    PRESET_PARCELS,
    build_connectome_view,
    load_parcel_metadata,
    run_hopf_experiment,
    run_lesion_experiment,
    run_stimulation,
)


def build_demo() -> gr.Blocks:
    """Construct the multi-tab Gradio Blocks application."""
    meta = load_parcel_metadata()
    parcel_choices: list[str] = meta["parcel_choices"]
    net_names: list[str] = meta["net_names"]
    lesion_choices = [f"Network: {n}" for n in net_names] + parcel_choices

    default_parcel = parcel_choices[0]  # 0: L_V1_ROI (Visual1)
    default_lesion = "Network: Visual1"

    with gr.Blocks(
        title="Universal Brain Sim — 3D Connectome & Perturbation Lab",
        theme=gr.themes.Base(primary_hue="sky", secondary_hue="emerald"),
    ) as demo:
        gr.Markdown(
            """
            # 🧠 Universal Brain Sim — Interactive 3D Connectome Explorer
            **Zero-SGD simulator extraction from frozen `facebook/universal-brain-*` weights** — explore the extracted 407-region human cortical/subcortical connectome, run focal TMS/DBS stimulation, simulate virtual lesions & diaschisis, and drive 10 Hz Hopf oscillations.

            [Model Card](https://huggingface.co/TimeLordRaps/universal-brain-sim) · [GitHub Code & Tests](https://github.com/TimeLordRaps/universal-brain-sim) · [Paper PDF](https://huggingface.co/TimeLordRaps/universal-brain-sim/blob/main/universal_brain_sim.pdf)
            """
        )

        with gr.Tabs():
            # ------------------------------------------------------------------
            # Tab 1: 3D Brain Connectome & Focal Stimulation
            # ------------------------------------------------------------------
            with gr.Tab("⚡ 3D Focal Stimulation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        stim_model = gr.Dropdown(
                            choices=MODEL_CHOICES,
                            value="up_ensemble",
                            label="Extracted Connectome Model",
                        )
                        stim_parcel = gr.Dropdown(
                            choices=parcel_choices,
                            value=default_parcel,
                            label="Target Cortical Parcel (Glasser-360)",
                            filterable=True,
                        )
                        gr.Markdown("**Quick Presets:**")
                        with gr.Row():
                            preset_btns = [
                                (name, gr.Button(name.split("(")[0].strip(), size="sm"))
                                for name in list(PRESET_PARCELS.keys())[:3]
                            ]
                        with gr.Row():
                            preset_btns += [
                                (name, gr.Button(name.split("(")[0].strip(), size="sm"))
                                for name in list(PRESET_PARCELS.keys())[3:]
                            ]
                        stim_regime = gr.Radio(
                            choices=["linear", "tanh", "hill"],
                            value="linear",
                            label="Dynamical Regime",
                        )
                        stim_color = gr.Radio(
                            choices=["Activity", "CAB-NP Network"],
                            value="Activity",
                            label="3D Node Coloring",
                        )
                        with gr.Row():
                            stim_cap = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Spectral Cap ||A||₂")
                            stim_topk = gr.Slider(4, 128, value=32, step=4, label="Top-k Edges/Region")
                        with gr.Row():
                            stim_steps = gr.Slider(5, 50, value=20, step=1, label="Steps")
                            stim_amp = gr.Slider(0.2, 3.0, value=1.0, step=0.1, label="Drive Amplitude")
                        with gr.Row():
                            stim_leak = gr.Slider(0.0, 0.9, value=0.0, step=0.1, label="Leak (0 = standard)")
                            stim_edges = gr.Slider(0, 80, value=32, step=4, label="3D Edges Drawn")
                        gr.Markdown("**Brain Slices & Pull-Out Model:**")
                        with gr.Row():
                            stim_axis = gr.Radio(
                                choices=["Axial (Z)", "Coronal (Y)", "Sagittal (X)"],
                                value="Axial (Z)",
                                label="Slice Axis",
                            )
                            stim_nslices = gr.Slider(4, 12, value=8, step=1, label="Slices")
                        with gr.Row():
                            stim_explode = gr.Slider(0, 30, value=10, step=2, label="Slide / Explode Gap (mm)")
                            stim_pull = gr.Dropdown(
                                choices=["None"] + [f"Slice {i}" for i in range(1, 13)],
                                value="None",
                                label="Pull Out Slice",
                            )
                        stim_pulldist = gr.Slider(0, 160, value=95, step=5, label="Pull-Out Distance (mm)")
                        stim_btn = gr.Button("Run Focal Stimulation", variant="primary")

                    with gr.Column(scale=2):
                        stim_3d = gr.Plot(label="3D MNI Brain Connectome")
                        stim_summary = gr.Markdown()
                        stim_trace = gr.Plot(label="Regional Time-Course")
                        stim_table = gr.Dataframe(
                            headers=["Idx", "Parcel", "Hemi", "CAB-NP Network", "Final Activity"],
                            datatype=["number", "str", "str", "str", "number"],
                            label="Top-12 Responding Regions",
                            interactive=False,
                        )

                stim_inputs = [
                    stim_model,
                    stim_parcel,
                    stim_regime,
                    stim_leak,
                    stim_cap,
                    stim_topk,
                    stim_steps,
                    stim_amp,
                    stim_edges,
                    stim_color,
                    stim_axis,
                    stim_nslices,
                    stim_explode,
                    stim_pull,
                    stim_pulldist,
                ]
                stim_outputs = [stim_3d, stim_trace, stim_summary, stim_table]
                stim_btn.click(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_model.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_parcel.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_color.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_axis.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_nslices.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_explode.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_pull.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
                stim_pulldist.change(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)

                for preset_name, btn in preset_btns:
                    idx = PRESET_PARCELS[preset_name]
                    btn.click(
                        lambda p_idx=idx: parcel_choices[p_idx],
                        inputs=None,
                        outputs=stim_parcel,
                    )

            # ------------------------------------------------------------------
            # Tab 2: Connectome Matrix & CAB-NP 12-Network Architecture
            # ------------------------------------------------------------------
            with gr.Tab("🕸️ Connectome & Networks"):
                with gr.Row():
                    conn_model = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value="up_ensemble",
                        label="Extracted Connectome Model",
                    )
                    conn_kind = gr.Dropdown(
                        choices=[
                            "Operator A (sparse/capped)",
                            "Raw Gram Similarity",
                            "Resolvent FC (I - A)^(-1)",
                            "Steady-State Covariance",
                        ],
                        value="Operator A (sparse/capped)",
                        label="Matrix Representation",
                    )
                    conn_sort = gr.Radio(
                        choices=["CAB-NP 12 Functional Networks", "Hemisphere (L 180 | R 180)"],
                        value="CAB-NP 12 Functional Networks",
                        label="Parcel Ordering",
                    )
                with gr.Row():
                    conn_cap = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Spectral Cap ||A||₂")
                    conn_topk = gr.Slider(4, 128, value=32, step=4, label="Top-k Edges/Region")
                    conn_btn = gr.Button("Refresh Connectome View", variant="primary")

                conn_stats = gr.Markdown()
                with gr.Row():
                    conn_mat_plot = gr.Plot(label="360×360 Cortical Connectome")
                    conn_net_plot = gr.Plot(label="12×12 CAB-NP Network Block Matrix")

                conn_inputs = [conn_model, conn_kind, conn_sort, conn_cap, conn_topk]
                conn_outputs = [conn_mat_plot, conn_net_plot, conn_stats]
                conn_btn.click(build_connectome_view, inputs=conn_inputs, outputs=conn_outputs)
                conn_model.change(build_connectome_view, inputs=conn_inputs, outputs=conn_outputs)
                conn_kind.change(build_connectome_view, inputs=conn_inputs, outputs=conn_outputs)
                conn_sort.change(build_connectome_view, inputs=conn_inputs, outputs=conn_outputs)

            # ------------------------------------------------------------------
            # Tab 3: Virtual Lesion & Diaschisis Lab
            # ------------------------------------------------------------------
            with gr.Tab("🩹 Virtual Lesion & Diaschisis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        les_model = gr.Dropdown(
                            choices=MODEL_CHOICES,
                            value="up_ensemble",
                            label="Extracted Connectome Model",
                        )
                        les_target = gr.Dropdown(
                            choices=lesion_choices,
                            value=default_lesion,
                            label="Lesion Target (Network or Parcel)",
                            filterable=True,
                        )
                        les_mode = gr.Radio(
                            choices=["both", "outgoing", "incoming"],
                            value="both",
                            label="Silencing Mode",
                        )
                        les_probe = gr.Dropdown(
                            choices=parcel_choices,
                            value=parcel_choices[180],  # R_V1_ROI
                            label="Stimulation Probe Parcel",
                            filterable=True,
                        )
                        with gr.Row():
                            les_cap = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Spectral Cap")
                            les_topk = gr.Slider(4, 128, value=32, step=4, label="Top-k")
                        les_steps = gr.Slider(5, 50, value=20, step=1, label="Steps")
                        les_btn = gr.Button("Run Virtual Lesion", variant="primary")

                    with gr.Column(scale=2):
                        les_3d = gr.Plot(label="3D Diaschisis Map (Lesioned − Baseline)")
                        les_md = gr.Markdown()
                        les_bar = gr.Plot(label="Baseline vs Post-Lesion")
                        les_table = gr.Dataframe(
                            headers=["Idx", "Parcel", "Hemi", "Network", "Baseline", "Lesioned", "Delta"],
                            datatype=["number", "str", "str", "str", "number", "number", "number"],
                            label="Top-12 Most Disrupted Regions",
                            interactive=False,
                        )

                les_inputs = [les_model, les_target, les_mode, les_probe, les_cap, les_topk, les_steps]
                les_outputs = [les_3d, les_bar, les_md, les_table]
                les_btn.click(run_lesion_experiment, inputs=les_inputs, outputs=les_outputs)
                les_model.change(run_lesion_experiment, inputs=les_inputs, outputs=les_outputs)

            # ------------------------------------------------------------------
            # Tab 4: 10 Hz Hopf Oscillatory Wave Lab
            # ------------------------------------------------------------------
            with gr.Tab("🌊 Hopf Oscillations"):
                with gr.Row():
                    with gr.Column(scale=1):
                        hopf_model = gr.Dropdown(
                            choices=MODEL_CHOICES,
                            value="up_ensemble",
                            label="Extracted Connectome Model",
                        )
                        hopf_parcel = gr.Dropdown(
                            choices=parcel_choices,
                            value=default_parcel,
                            label="Oscillatory Drive Parcel",
                            filterable=True,
                        )
                        hopf_freq = gr.Slider(1.0, 40.0, value=10.0, step=0.5, label="Frequency (Hz) — 10 Hz Alpha")
                        hopf_mu = gr.Slider(-1.5, 0.2, value=-0.5, step=0.05, label="Bifurcation μ (<0 damped)")
                        hopf_gain = gr.Slider(0.0, 1.5, value=0.50, step=0.05, label="Coupling Gain g")
                        with gr.Row():
                            hopf_amp = gr.Slider(0.2, 3.0, value=1.0, step=0.1, label="Drive Amplitude")
                            hopf_steps = gr.Slider(40, 240, value=120, step=20, label="Steps (dt=5ms)")
                        with gr.Row():
                            hopf_cap = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="Spectral Cap")
                            hopf_topk = gr.Slider(4, 128, value=32, step=4, label="Top-k")
                        hopf_btn = gr.Button("Simulate Hopf Waves", variant="primary")

                    with gr.Column(scale=2):
                        hopf_3d = gr.Plot(label="3D Oscillation Amplitude |z|")
                        hopf_md = gr.Markdown()
                        hopf_wave = gr.Plot(label="Oscillatory Phase Waveforms Re(z)")
                        hopf_table = gr.Dataframe(
                            headers=["Idx", "Parcel", "Hemi", "Network", "Amplitude |z|"],
                            datatype=["number", "str", "str", "str", "number"],
                            label="Top-12 Oscillating Regions",
                            interactive=False,
                        )

                hopf_inputs = [
                    hopf_model,
                    hopf_parcel,
                    hopf_freq,
                    hopf_mu,
                    hopf_gain,
                    hopf_amp,
                    hopf_steps,
                    hopf_cap,
                    hopf_topk,
                ]
                hopf_outputs = [hopf_3d, hopf_wave, hopf_md, hopf_table]
                hopf_btn.click(run_hopf_experiment, inputs=hopf_inputs, outputs=hopf_outputs)
                hopf_model.change(run_hopf_experiment, inputs=hopf_inputs, outputs=hopf_outputs)

        # Populate all 4 tabs on initial page load
        demo.load(run_stimulation, inputs=stim_inputs, outputs=stim_outputs)
        demo.load(build_connectome_view, inputs=conn_inputs, outputs=conn_outputs)
        demo.load(run_lesion_experiment, inputs=les_inputs, outputs=les_outputs)
        demo.load(run_hopf_experiment, inputs=hopf_inputs, outputs=hopf_outputs)

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
