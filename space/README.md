---
title: Universal Brain Sim
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.15.0
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
short_description: 3D Connectome & Perturbation Lab extracted from Universal Brain
models:
  - TimeLordRaps/universal-brain-sim
---

# Universal Brain Sim — Interactive 3D Connectome Explorer

Interactive Gradio + Plotly playground for **[TimeLordRaps/universal-brain-sim](https://huggingface.co/TimeLordRaps/universal-brain-sim)** ([GitHub](https://github.com/TimeLordRaps/universal-brain-sim)):

- **3D Focal Stimulation (TMS / DBS):** Stimulate any of the 360 Glasser cortical parcels (plus 47 subcortical structures) in 3D MNI space, inspect live contralateral homotopic retrieval, and view excitatory/inhibitory connectome edges and activation trajectories.
- **Connectome & CAB-NP Network Matrix:** Explore the extracted 407×407 coupling operator `A`, raw Gram similarity, analytical resolvent `(I - A)⁻¹`, and 12×12 Cole-Anticevic functional network block matrix across all 4 model scales (`xtiny`, `tiny`, `small`, `base`, and ensembles).
- **Virtual Lesion & Diaschisis Lab:** Silence individual parcels or entire functional networks and measure network-wide diaschisis specificity.
- **Hopf Oscillatory Waves:** Drive coupled Stuart–Landau oscillators (default 10 Hz alpha) on the extracted connectome.

## Licensing

- **Code:** Apache-2.0
- **Extracted connectome operators** derived from `facebook/universal-brain-*` weights: CC-BY-NC-4.0 (non-commercial research only).
