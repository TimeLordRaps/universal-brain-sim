"""Tests for neuroanatomy validation metrics and perturbation benchmarks."""

from __future__ import annotations

import numpy as np

from universal_brain_sim.controls import shuffled_operator
from universal_brain_sim.dynamics import ReferenceBrain
from universal_brain_sim.operator import BrainOperator, build_coupling_operator
from universal_brain_sim.validation import (
    evaluate_cabnp_network_modularity,
    evaluate_hemispheric_connectome_symmetry,
    evaluate_homotopic_symmetry,
    evaluate_modality_clustering,
    evaluate_stimulation_propagation,
    evaluate_virtual_lesion_diaschisis,
)


def _synthetic_bilateral(n_hemi: int = 24) -> BrainOperator:
    rng = np.random.default_rng(123)
    left = rng.normal(size=(n_hemi, 48))
    right = left + 0.15 * rng.normal(size=(n_hemi, 48))
    feats = np.vstack([left, right])
    feats -= feats.mean(axis=0, keepdims=True)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    sim = feats @ feats.T
    op = build_coupling_operator(sim, spectral_cap=0.8)
    return BrainOperator(similarity=sim, operator=op, parcel_norms=np.ones(2 * n_hemi))


def test_homotopic_and_lr_symmetry_beat_shuffled() -> None:
    real = _synthetic_bilateral(24)
    shuf = shuffled_operator(real, seed=0)

    h_real = evaluate_homotopic_symmetry(real.similarity, n_hemi=24)
    h_shuf = evaluate_homotopic_symmetry(shuf.similarity, n_hemi=24)
    assert h_real["top1_accuracy"] > 0.9
    assert h_shuf["top1_accuracy"] < 0.25

    lr_real = evaluate_hemispheric_connectome_symmetry(real.similarity, n_hemi=24, n_boot=100)
    lr_shuf = evaluate_hemispheric_connectome_symmetry(shuf.similarity, n_hemi=24, n_boot=100)
    assert lr_real["pearson_r"] > 0.8
    assert lr_shuf["pearson_r"] < 0.3


def test_stimulation_and_lesion_diaschisis_specificity() -> None:
    real = _synthetic_bilateral(24)
    brain = ReferenceBrain(real.operator)
    stim = evaluate_stimulation_propagation(brain, n_hemi=24)
    assert stim["top1_accuracy"] > 0.9

    dias = evaluate_virtual_lesion_diaschisis(brain, sample_regions=list(range(0, 24, 3)), n_hemi=24)
    assert dias["diaschisis_specificity_ratio"] > 1.5
    assert dias["homolog_gt_remote_fraction"] > 0.7


def test_modality_clustering_metric() -> None:
    # Construct 3 ephys vectors near +e0, 2 hemo vectors near +e1
    m = np.zeros((5, 8))
    m[0, 0] = 1.0; m[0, 2] = 0.1
    m[1, 0] = 1.0; m[1, 3] = 0.1
    m[2, 0] = 1.0; m[2, 4] = 0.1
    m[3, 1] = 1.0; m[3, 5] = 0.1
    m[4, 1] = 1.0; m[4, 6] = 0.1
    res = evaluate_modality_clustering(m)
    assert res["within_physics_mean_cos"] > 0.9
    assert res["cross_physics_mean_cos"] < 0.05
    assert res["separation_gap"] > 0.85


def test_cabnp_network_modularity_metric() -> None:
    # 20 parcels per hemisphere, 2 networks (10 each) with block-diagonal intra-hemi signal
    n_hemi = 20
    nets = np.array([1] * 10 + [2] * 10 + [1] * 10 + [2] * 10)
    rng = np.random.default_rng(5)
    m = rng.normal(0.0, 0.05, size=(40, 40))
    m = 0.5 * (m + m.T)
    same = nets[:, None] == nets[None, :]
    m[same] += 0.4
    res = evaluate_cabnp_network_modularity(m, nets, n_hemi=n_hemi, n_boot=50)
    assert res["enrichment"] > 0.3
    assert res["ci95_low"] > 0.25
