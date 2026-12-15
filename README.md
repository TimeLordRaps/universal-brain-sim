<div align="center">

<h3>Universal Brain Sim: extracting an executable neural dynamics simulator from Meta FAIR's Universal Brain weights</h3>

<p><strong>Zero-SGD simulator extraction for human brain connectomics:</strong> read a 407-region static connectome operator <em>and</em> the full 12-layer <code>TitanTransformer</code> trunk directly out of frozen <code>facebook/universal-brain-base</code> weights with zero SGD, compile them into exact PyTorch / NumPy replay modules under fail-closed trace gates, and simulate focal stimulation, state-conditioned asymmetric perturbations, cross-modal EEG→fMRI coupling, and virtual lesions — extending the foundation-model simulator-extraction approach of <a href="https://github.com/TimeLordRaps/cellgemma-plus">CellSim</a> and <a href="https://github.com/TimeLordRaps/esmfold2-simulator">ESMFold2 Simulator</a> (building on the broader Program-As-Weights / neural compilation paradigm of RASP, Tracr, and looped transformers).</p>

[![CI](https://github.com/TimeLordRaps/universal-brain-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/TimeLordRaps/universal-brain-sim/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![Base model](https://img.shields.io/badge/Base%20model-facebook%2Funiversal--brain--base-2563eb)](https://huggingface.co/facebook/universal-brain-base)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-TimeLordRaps%2Funiversal--brain--sim-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/TimeLordRaps/universal-brain-sim)
[![HF Space](https://img.shields.io/badge/HF%20Space-3D%20Connectome%20Lab-ff7e00?logo=huggingface&logoColor=white)](https://huggingface.co/spaces/TimeLordRaps/universal-brain-sim)
[![GitHub](https://img.shields.io/badge/GitHub-TimeLordRaps%2Funiversal--brain--sim-181717?logo=github)](https://github.com/TimeLordRaps/universal-brain-sim)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-10b981)](https://timelordraps.github.io/universal-brain-sim/)

</div>

---

> **Disclaimer:** `universal-brain-sim` is an independent open-source research project. It is not affiliated with, maintained by, or endorsed by Meta AI / FAIR. `facebook/universal-brain-base` weights are released by Meta under **CC-BY-NC-4.0** (non-commercial research only); code in this repository is Apache-2.0. This software is for computational research only and is not validated for clinical, diagnostic, or surgical use.

---

## Why this exists

Meta FAIR's [`facebook/universal-brain-base`](https://huggingface.co/facebook/universal-brain-base) is a 12-layer, 85M-parameter transformer pretrained via masked autoencoding on 113,000 hours of human brain recordings across five modalities (EEG, MEG, iEEG, fMRI, fNIRS). Normally it is used as a black-box feature extractor: recording in, embeddings out.

This project asks the CellSim / ESMFold2-Sim question of Universal Brain: **does the frozen checkpoint already contain a usable dynamical connectome operator over human brain regions that can be extracted with zero gradient updates and executed as a standalone perturbation simulator?**

### What lives inside the frozen weights

Inspecting `facebook/universal-brain-base/model.safetensors` reveals two structured anatomical objects directly inside the input tokenizers:

1. **407-region fMRI Glasser + subcortex projection (`tokenizers.fmri.input_proj.module.weight`, shape `[407, 1678, 64]`):**
   360 Glasser HCP-MMP1.0 cortical parcels (180 Left + 180 Right) plus 47 subcortical structures, each projecting surface/volume vertices through $W_i \in \mathbb{R}^{1678 \times 64}$ into a shared 64-D bottleneck before the 12-layer encoder.
   - Its trace-normalized off-diagonal Gram matrix
     $$\hat{G}_i = \frac{W_i^\top W_i}{\operatorname{tr}(W_i^\top W_i)} \odot (1 - I_{64})$$
     removes all scalar parcel-size / Frobenius-norm confounds (invariant to arbitrary per-parcel rescaling to $10^{-12}$) and isolates pure 64-D subspace covariance orientation.
   - Pairwise mean-centered cosine similarity across $\hat{G}_i$ recovers **88.3% Top-1 homotopic Left–Right retrieval** (159/180 cortical parcels find their exact contralateral mirror as #1 out of 180; median rank **1.0 / 180**, chance **0.56%**, **159× chance**) and an intra-hemispheric Left–Left vs Right–Right connectome correlation of **$r = +0.7581$** (95% bootstrap CI `[+0.7494, +0.7664]` across 16,110 parcel pairs).
2. **Five modality embeddings (`tokenizers.<mod>.encoder_modality_embed`, shape `[768]`):**
   Without supervision on sensor physics, the frozen modality vectors self-organize into **electrophysiology** (EEG/MEG/iEEG mean cosine `+0.128`) vs **hemodynamics** (fMRI/fNIRS cosine `+0.221`), with cross-physics cosine `-0.041` (separation gap `+0.193`).

---

## Simulator Extraction Contract & Validation

Following CellSim (`virtual_cell`) and ESMFold2-Sim (`torch_energy`):

1. **NumPy specification first** (`src/universal_brain_sim/dynamics.py`): `ReferenceBrain` defines contractive linear propagation ($x_{t+1} = u_0 + A x_t$, exact fixed point $(I-A)^{-1} u_0$) and leaky nonlinear neural-mass regimes (`tanh` and bounded Hill saturation $x / (k + x^2)$), plus focal stimulation and virtual lesioning.
2. **Exact PyTorch compilation second** (`src/universal_brain_sim/torch_brain.py`): `CompiledBrain(nn.Module)` replays `ReferenceBrain` with frozen weights (zero SGD) and exposes exact autograd stimulation sensitivities $\partial \text{readout} / \partial u_0$.
3. **Fail-closed trace gate** (`verify_torch_replay`): raises `RuntimeError` unless `max_relative_error < 1e-2` and `min_correlation > 0.99` across probe trajectories before any neuroscience metric is scored.

### Trace Gate Results (`scripts/validate_universal_brain.py`, CPU)

| Dynamical Regime | Gate | Max Relative Error | Min Correlation |
|---|---|---:|---:|
| `linear` (`leak=0.0`) | **PASS** | `1.139e-16` | `1.000000000000` |
| `tanh_leaky` (`leak=0.5`) | **PASS** | `1.145e-16` | `1.000000000000` |
| `hill_leaky` (`leak=0.5`) | **PASS** | `1.142e-16` | `1.000000000000` |

### Connectome & Perturbation Validation vs Negative Controls (`facebook/universal-brain-base`, CPU)

| Arm | Homo Top-1 | Med Rank (/180) | L–R Connectome $r$ | Stim Top-1 | Lesion Diaschisis |
|---|---:|---:|---:|---:|---:|
| **Real dense (`off_diag`, $\|A\|_2 = 0.85$)** | **88.3%** | **1.0** | **+0.7581** | 52.2% | 1.91× |
| **Real sparse (`top_k=16`)** | **88.3%** | **1.0** | **+0.7581** | **81.1%** | **5.43×** |
| **Real sparse (`top_k=32`)** | **88.3%** | **1.0** | **+0.7581** | **83.9%** | **3.47×** |
| Control: scalar size-only ($\|W_i\|_F$) | 5.0% | 20.5 | +0.9531* | 1.7% | 1.15× |
| Control: shuffled parcels | 1.1% | 91.5 | -0.0082 | 2.8% | 1.25× |
| Control: random symmetric | 0.6% | 106.0 | +0.0026 | 0.6% | 0.72× |

*\*Confound disclosure:* `control_size_only` achieves high `L–R r` (`+0.9531`) solely because left and right homologous Glasser parcels have similar surface areas ($\|W_i\|_F \approx \|W_{i+180}\|_F$), while collapsing to near-chance on homotopic retrieval (`5.0%`), stimulation propagation (`1.7%`), and lesion diaschisis (`1.15×`). The `off_diag` Gram extractor divides out $\operatorname{tr}(G_i) = \|W_i\|_F^2$ analytically and still achieves **88.3%** homotopic Top-1, **83.9%** stimulation Top-1 (`k=32`), and **5.43×** lesion diaschisis specificity (`k=16`, homologous > remote on 90% of tested lesions).

Full machine-readable numbers are saved in [`validation_universal_brain.json`](validation_universal_brain.json).

### External Functional Benchmark: Cole-Anticevic 12-Network Partition (CAB-NP)

Evaluating intra-hemispheric pairs only (excluding all contralateral homotopic pairs) against the independent resting-state fMRI **Cole-Anticevic Brain-wide Network Partition** ([Ji et al., 2019](https://github.com/ColeLab/ColeAnticevicNetPartition), saved locally in [`data/glasser360_cabnp.json`](data/glasser360_cabnp.json)):

| Arm | Within-Network Mean | Between-Network Mean | Enrichment (95% Bootstrap CI) |
|---|---:|---:|---:|
| **Real (`base`, `off_diag`)** | **+0.0507** | +0.0320 | **+0.0187** `[+0.0162, +0.0212]` |
| Control: shuffled parcels | +0.0098 | +0.0068 | +0.0030 `[-0.0007, +0.0066]` |
| Control: random symmetric | -0.0007 | +0.0000 | -0.0007 `[-0.0043, +0.0028]` |

### Spatial-Proximity Control & Empirical HCP S1200 FC (`scripts/empirical_hcp_benchmark.py`)

Using exact 3D MNI centroids for all 360 Glasser parcels ([`data/glasser360_centroids.json`](data/glasser360_centroids.json)), `base` achieves **$r = +0.1332$** (`[+0.1237, +0.1423]`) against measured HCP S1200 resting-state FC (64,620 pairs), **$r_{\text{partial}} = +0.0938$** after regressing out $d$, $1/d$, and $\log d$, and **$+0.0961$** on strictly long-range connections ($d > 60\text{ mm}$), while `control_size_only` anti-correlates ($-0.0677$ raw, $-0.0927$ distance-partialed).

### Oscillatory Hopf Neural-Mass Extension (`src/universal_brain_sim/hopf.py`)

`HopfBrain` and frozen PyTorch `CompiledHopfBrain` simulate coupled Stuart–Landau oscillators ($z_{t+1} = z_t + \Delta t[(\mu + i\omega - |z_t|^2)z_t + g A z_t + u_t]$) under a fail-closed trace gate ($\max\text{rel.\ err} = 2.602 \times 10^{-18}$, $r = 1.000000000000$). Stimulating 30 cortical parcels with a 10 Hz alpha drive ($\gamma = 0.50, k = 32$) yields **80.0%** Top-1 contralateral homotopic retrieval (median rank **1.0 / 180**) and a **32.02×** homotopic-to-non-homotopic amplitude ratio (vs `0.47×` shuffled, `0.40×` random; [`hopf_benchmark_results.json`](hopf_benchmark_results.json)).

### 4-Scale Scaling Law (`xtiny` → `tiny` → `small` → `base`, `scripts/scale_sweep.py`)

Extracting across all four released checkpoints reveals two opposing scaling regimes: **parcel-level homotopic & stimulation specificity** increases monotonically with model width, whereas **coarse network & modality-physics separation** is sharpest at smaller bottlenecks (`xtiny`):

| Checkpoint | Encoder Params | Homo Top-1 | L–R $r$ | CAB-NP Enrichment | Stim Top-1 (`k=16`) | Stim Top-1 (`k=32`) | Diaschisis (`k=16`) | Modality Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `universal-brain-xtiny` | 1.6M | 68.9% | **+0.7876** | **+0.0486** | 50.0% | 32.2% | 5.27× | **+0.527** |
| `universal-brain-tiny` | 5.3M | 74.4% | +0.6696 | +0.0446 | 62.2% | 56.7% | 6.26× | +0.269 |
| `universal-brain-small` | 21M | 80.0% | +0.7090 | +0.0414 | 69.4% | 63.3% | **6.58×** | +0.225 |
| **`universal-brain-base`** | 85M | **88.3%** | +0.7581 | +0.0187 | **81.1%** | **83.9%** | 5.43× | +0.193 |

Full results in [`scale_sweep_results.json`](scale_sweep_results.json).

### Spectral-Cap × Sparsity Pareto Sweep (`scripts/pareto_sweep.py`)

Just like CellSim's gain-cap sweep, pushing `spectral_cap` to `0.99` causes `cond(I - A)` to blow up (`102–150`) and multi-hop diffusion washes out focal stimulation (`Stim Top-1` drops to `2.2%–45.0%`). The clean operating point is **`spectral_cap = 0.50, top_k = 32`** (`cond(I - A) = 2.30`), which hits **`88.3%` Stim Top-1** (matching the static homotopic ceiling) with **16.52×** response ratio and **14.50×** lesion diaschisis specificity (full sweep in [`pareto_sweep_results.json`](pareto_sweep_results.json)).

### Refined Multi-Scale & `up_proj`-Metric Ensemble + Analytical Resolvent (`scripts/refined_ensemble_benchmark.py`)

Combining the four checkpoint scales (`xtiny` 0.15, `tiny` 0.20, `small` 0.25, `base` 0.40) and weighting the 64-D bottleneck Gram matrix by the encoder's `up_proj` metric ($U^\top U$ from `tokenizers.fmri.input_proj.module.up.weight`, preserving exact per-parcel scale invariance) yields substantial gains across connectome symmetry, CAB-NP modularity, empirical HCP-FC alignment, lesion diaschisis, and 10 Hz Hopf retrieval. Computing the multi-hop linear fixed-point resolvent $(I - A)^{-1}$ at `k=32, cap=0.50` (`ReferenceBrain.resolvent_fc()`) further boosts distance-partialed HCP-FC correlation:

| Model (`k=32, cap=0.50` for dynamics) | Homo Top-1 | L–R $r$ | CAB-NP Enrich. | HCP-FC $r$ | Resolvent $r_{\text{partial}}$ | Diaschisis | Hopf Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` (`off_diag`) | 88.3% | +0.7581 | +0.0187 | +0.1332 | +0.1163 | 14.50× | 80.0% |
| **`up_ensemble_4scale`** | 87.2% | **+0.8233** | +0.0316 | **+0.1593** | **+0.1252** | **36.30×** | **90.0%** |
| **`hybrid_ensemble_4scale`** | **89.4%** | +0.8079 | **+0.0328** | +0.1482 | +0.1239 | 24.95× | **90.0%** |

Full 500-bootstrap CIs and fail-closed trace gates (`linear` `2.15e-16`, `tanh_leaky` `1.14e-16`, `hill_leaky` `5.71e-17`, `hopf` `5.42e-20`) are saved in [`refined_benchmark_results.json`](refined_benchmark_results.json), with pre-extracted operators in [`data/universal_brain_up_ensemble_connectome.npz`](data/universal_brain_up_ensemble_connectome.npz) and [`data/universal_brain_ensemble_connectome.npz`](data/universal_brain_ensemble_connectome.npz).

### v2 General Trunk, State-Conditioned Directed Jacobians & Cross-Modal EEG→fMRI (`src/universal_brain_sim/encoder.py`, `scripts/validate_v2_directed_trunk.py`)

In v1, extracting solely from the symmetric Gram matrix $\hat{G}_i$ of `tokenizers.fmri.input_proj.module.weight` produced a **symmetric, state-independent** 407-region fMRI coupling operator ($A = A^\top$). **v2** adds a standalone pure-NumPy + PyTorch mirror of the full 12-layer `TitanTransformer` trunk (`UniversalBrainEncoder`: 4 register tokens, Pre-RMSNorm `eps=1e-5`, SwiGLU, Fourier 3D spatial + temporal embeddings) verified directly against the frozen `facebook/universal-brain-base` checkpoint on RTX 4090:

- **Full 12-layer encoder trace gate (`verify_encoder_replay`):** **PASS** at `max_rel_err = 3.823e-07`, `corr = 1.00000000` (pure-NumPy vs PyTorch forward pass with `float64` stability fixes in `_RMSNorm` and attention softmax).
- **State-conditioned asymmetric directed Jacobians (`extract_directed_jacobian`):** Probing parcel responses through the full 12-layer trunk produces a genuinely asymmetric directed coupling operator (`||J - J^T|| / ||J|| = 0.5745`) that shifts across brain states (`vis-rest` divergence `0.3980`, `vis-mot` divergence `0.3980`).
- **Measured generality boundary (1-D scalar probing vs 64-D bottleneck + hybrid):** Scalar 1-D parcel probing through the trunk loses the 64-D vertex subspace (`HomoTop1 = 0.0%` raw mean-space, `1.1%` `svd1_nospace`), although `svd1_nospace` still yields empirical HCP partial correlation (`+0.0737`) and compiles cleanly into an asymmetric `CompiledBrain` (`rel = 1.128e-16`, `asym = 0.2480`). Combining v1 `up_ensemble` with `svd1_nospace` directed trunk (`hybrid_v1_plus_trunk_directed`) preserves asymmetric directionality (`asym = 0.9532`, gate `1.234e-16`), **50.6% Homo Top-1** (median rank `1.0`), **L–R $r = +0.5344$** (`+0.6800` resolvent), and **HCP-FC $r = +0.1521$** ($r_{\text{partial}} = +0.1227$).
- **Cross-modal EEG→fMRI probing (`probe_crossmodal_coupling`):** Perturbing standard 19-channel 10–20 EEG inputs and reading out all 360 Glasser cortical parcels through the joint encoder shows statistically localized coupling (`corr(|coup|, 1/d) = +0.3820`; top-5 coupled EEG-to-parcel pairs have mean MNI distance **48.4 mm** vs **91.4 mm** random baseline).

Machine-readable v2 results and pre-extracted asymmetric Jacobian are saved in [`directed_trunk_results.json`](directed_trunk_results.json) and [`data/universal_brain_base_directed_jacobian.npz`](data/universal_brain_base_directed_jacobian.npz). Note on remaining scope limits: exact 64-D vertex-resolved fMRI token replay requires passing all 1,678 vertices per parcel rather than 1-D scalar parcel drives, and arbitrary subject-specific cortical surfaces still require vertex-wise projection into the Glasser-407 / 10–20 sensor layouts.

---

## Quickstart

```bash
pip install -e ".[dev]"                # CPU-only: spec, CompiledBrain, trace gate, controls
python -m pytest tests -v              # 40 tests (incl. v2 encoder, RK4 Hopf & Space), ~50 s

# Run the full CPU validation suite on the extracted 407-region operator (~15 s)
python scripts/validate_universal_brain.py

# Simulate focal stimulation of Left parcel 0
universal-brain-sim stimulate --region 0 --steps 20 --top 5

# Launch the interactive 3D Connectome & Perturbation Gradio Space locally
pip install -e ".[space]"
python space/app.py

# Re-extract directly from Hugging Face facebook/universal-brain-base (zero SGD)
pip install -e ".[extract]"
python scripts/extract_connectome.py --model facebook/universal-brain-base --mode off_diag
```

---

## Provenance, Prior Work & Relationship to CellSim / ESMFold2 Simulator

- **Prior Program-As-Weights / Neural Compilation & Model-Extraction Literature:** Compiling symbolic or algebraic specifications into neural network weights originates in prior work including **Program-As-Weights** (Zhang et al., 2026, `arXiv:2607.02512`), **RASP** (Weiss, Goldberg & Yahav, ICML 2021), **Tracr** (Lindner et al., NeurIPS 2023), **Learning Transformer Programs** (Friedman et al., NeurIPS 2023), **Looped Transformers as Programmable Computers** (Giannou et al., ICML 2023), and Siegelmann & Sontag (JCSS 1995). World-model and symbolic-model extraction from neural networks builds on Cranmer et al. (NeurIPS 2020), Li et al. (ICLR 2023), and Vafa et al. (NeurIPS 2024).
- **Zero-SGD, Specification-First, Fail-Closed Trace-Gated Simulator Extraction (Tyler Roost):** Rather than hand-writing a symbolic program or training a surrogate, this line of work extracts empirical dynamical operators directly from frozen pretrained scientific foundation model weights with zero gradient updates, compiles them into exact PyTorch replay modules under a fail-closed trace gate against a NumPy specification, and validates them against negative controls and external benchmarks:
  - **[CellSim (`cellgemma-plus`)](https://github.com/TimeLordRaps/cellgemma-plus):** extracts a sparse, spectrally-capped gene regulatory operator from `google/cellgemma-e4b` embeddings and compiles it into an exact trace-gated virtual-cell simulator.
  - **[ESMFold2 Simulator (`esmfold2-simulator`)](https://github.com/TimeLordRaps/esmfold2-simulator):** extracts a pairwise residue energy landscape from `biohub/ESMFold2.1-Fast-Cutoff2025` distogram logits and compiles gradient minimization under a fail-closed trace gate.
  - **`universal-brain-sim`:** extracts a 407-region human cortical/subcortical connectome operator from `facebook/universal-brain-*` fMRI Gram subspaces and compiles focal-stimulation, virtual-lesion, and Hopf oscillatory dynamics (Euler and RK4 integrators) under the same fail-closed trace-gate and negative-control discipline.

## Zero-SGD Simulator Extraction Family

| Domain | Base Model | GitHub Repo | Hugging Face Model | Live Space |
|---|---|---|---|---|
| **Single-Cell GRN (CellSim / CellGemma+)** | `google/cellgemma-e4b` | [`cellgemma-plus`](https://github.com/TimeLordRaps/cellgemma-plus) | [`TimeLordRaps/cellsim`](https://huggingface.co/TimeLordRaps/cellsim) · [`cellgemma-plus`](https://huggingface.co/TimeLordRaps/cellgemma-plus) | [CellGemma+ Studio](https://huggingface.co/spaces/TimeLordRaps/cellgemma-plus) |
| **Protein Structure (ESM-Sim)** | `biohub/ESMFold2.1-Cutoff2025` | [`esmfold2-simulator`](https://github.com/TimeLordRaps/esmfold2-simulator) | [`TimeLordRaps/esm-sim`](https://huggingface.co/TimeLordRaps/esm-sim) | [ESM-Sim v2 Demo](https://huggingface.co/spaces/TimeLordRaps/esm-sim-demo) |
| **Materials (MACE-Materials-Sim)** | `mace_mp` (small) | [`mace-materials-sim`](https://github.com/TimeLordRaps/mace-materials-sim) | [`TimeLordRaps/mace-materials-sim`](https://huggingface.co/TimeLordRaps/mace-materials-sim) | [MACE EOS Explorer](https://huggingface.co/spaces/TimeLordRaps/mace-materials-sim-demo) |
| **Human Connectome (Universal Brain Sim)** | `facebook/universal-brain-*` | [`universal-brain-sim`](https://github.com/TimeLordRaps/universal-brain-sim) | [`TimeLordRaps/universal-brain-sim`](https://huggingface.co/TimeLordRaps/universal-brain-sim) | [3D Connectome Lab](https://huggingface.co/spaces/TimeLordRaps/universal-brain-sim) |

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Base model weights (`facebook/universal-brain-base`) remain subject to Meta's CC-BY-NC-4.0 license.
