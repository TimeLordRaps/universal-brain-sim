"""Zero-SGD operator extraction from frozen Universal Brain safetensors checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .operator import (
    MODALITY_NAMES,
    BrainOperator,
    GramMode,
    build_coupling_operator,
    centered_cosine_matrix,
    fuse_operators,
    parcel_gram_features,
)

FMRI_WEIGHT_KEY = "tokenizers.fmri.input_proj.module.weight"
UP_PROJ_WEIGHT_KEY = "tokenizers.fmri.input_proj.module.up.weight"


def resolve_checkpoint_path(
    model_id_or_path: str | Path = "facebook/universal-brain-base",
) -> Path:
    """Resolve a local safetensors file/directory or download from Hugging Face Hub."""
    p = Path(model_id_or_path)
    if p.is_file():
        return p
    if p.is_dir():
        candidate = p / "model.safetensors"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"No model.safetensors found in directory: {p}")

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=str(model_id_or_path),
        filename="model.safetensors",
    )
    return Path(downloaded)


def project_weights_through_up(
    weights: np.ndarray,
    up_weight: np.ndarray,
) -> np.ndarray:
    """Project parcel weights ``(N, V, R)`` into the encoder's ``up_proj`` metric.

    Using ``U = up.weight`` of shape ``(D_enc, R)``, transforms each parcel's
    bottleneck axes by ``(U^T U)^{1/2}`` so that the resulting Gram matrix
    ``W_proj^T W_proj`` reflects subspace covariance in the exact metric seen
    by the 12-layer TitanTransformer while remaining analytically invariant to
    per-parcel Frobenius rescaling.
    """
    w = np.asarray(weights, dtype=np.float64)
    up = np.asarray(up_weight, dtype=np.float64)
    if w.ndim != 3:
        raise ValueError(f"weights must be 3D (N, V, R), got {w.shape}")
    if up.ndim != 2 or up.shape[1] != w.shape[2]:
        raise ValueError(
            f"up_weight must have shape (D_enc, {w.shape[2]}), got {up.shape}"
        )
    u_gram = up.T @ up
    eigvals, eigvecs = np.linalg.eigh(u_gram)
    u_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
    return w @ u_sqrt


def extract_brain_operator(
    model_id_or_path: str | Path = "facebook/universal-brain-base",
    *,
    mode: GramMode = "off_diag",
    use_up_proj: bool = False,
    spectral_cap: float = 0.85,
    top_k: int | None = None,
    signed: bool = True,
) -> BrainOperator:
    """Extract a ``BrainOperator`` directly from frozen ``universal-brain`` weights.

    Reads ``tokenizers.fmri.input_proj.module.weight`` (shape ``(407, 1678, 64)``)
    and the five modality embeddings ``tokenizers.<mod>.encoder_modality_embed``
    using ``safetensors`` without running any training or external pipeline.
    When ``use_up_proj=True``, weights the 64-D bottleneck by
    ``tokenizers.fmri.input_proj.module.up.weight`` (shape ``(D_enc, 64)``).
    """
    from safetensors import safe_open

    ckpt_path = resolve_checkpoint_path(model_id_or_path)
    with safe_open(str(ckpt_path), framework="numpy", device="cpu") as f:
        keys = set(f.keys())
        if FMRI_WEIGHT_KEY not in keys:
            raise KeyError(
                f"Checkpoint {ckpt_path} does not contain {FMRI_WEIGHT_KEY!r}"
            )
        w_fmri = f.get_tensor(FMRI_WEIGHT_KEY).astype(np.float64)
        if use_up_proj:
            if UP_PROJ_WEIGHT_KEY not in keys:
                raise KeyError(
                    f"Checkpoint {ckpt_path} does not contain {UP_PROJ_WEIGHT_KEY!r}"
                )
            up_weight = f.get_tensor(UP_PROJ_WEIGHT_KEY).astype(np.float64)
            w_fmri_metric = project_weights_through_up(w_fmri, up_weight)
        else:
            w_fmri_metric = w_fmri

        mod_vecs = []
        for mod in MODALITY_NAMES:
            k = f"tokenizers.{mod}.encoder_modality_embed"
            if k in keys:
                mod_vecs.append(f.get_tensor(k).astype(np.float64))
        modality_embeddings = (
            np.stack(mod_vecs, axis=0) if len(mod_vecs) == len(MODALITY_NAMES) else None
        )

    parcel_norms = np.linalg.norm(w_fmri.reshape(w_fmri.shape[0], -1), axis=1)
    features = parcel_gram_features(w_fmri_metric, mode=mode)
    similarity = centered_cosine_matrix(features)
    operator = build_coupling_operator(
        similarity,
        spectral_cap=spectral_cap,
        top_k=top_k,
        signed=signed,
    )
    resolved_mode = f"up_{mode}" if use_up_proj else mode
    return BrainOperator(
        similarity=similarity,
        operator=operator,
        parcel_norms=parcel_norms,
        modality_embeddings=modality_embeddings,
        mode=resolved_mode,
        spectral_cap=spectral_cap,
        top_k=top_k,
        source_model=str(model_id_or_path),
    )


def extract_multiscale_operator(
    model_ids: Sequence[str | Path] = (
        "facebook/universal-brain-xtiny",
        "facebook/universal-brain-tiny",
        "facebook/universal-brain-small",
        "facebook/universal-brain-base",
    ),
    weights: Sequence[float] | None = (0.15, 0.20, 0.25, 0.40),
    *,
    mode: GramMode = "off_diag",
    use_up_proj: bool = True,
    hybrid_raw_and_up: bool = True,
    spectral_cap: float = 0.85,
    top_k: int | None = None,
    signed: bool = True,
) -> BrainOperator:
    """Extract and fuse a multi-scale connectome across Universal Brain checkpoints."""
    if hybrid_raw_and_up:
        raw_ops = [
            extract_brain_operator(
                m, mode=mode, use_up_proj=False, spectral_cap=spectral_cap, top_k=top_k, signed=signed
            )
            for m in model_ids
        ]
        up_ops = [
            extract_brain_operator(
                m, mode=mode, use_up_proj=True, spectral_cap=spectral_cap, top_k=top_k, signed=signed
            )
            for m in model_ids
        ]
        raw_fused = fuse_operators(
            raw_ops, weights=weights, spectral_cap=spectral_cap, top_k=top_k, signed=signed
        )
        up_fused = fuse_operators(
            up_ops, weights=weights, spectral_cap=spectral_cap, top_k=top_k, signed=signed
        )
        return fuse_operators(
            [raw_fused, up_fused],
            weights=(0.5, 0.5),
            spectral_cap=spectral_cap,
            top_k=top_k,
            signed=signed,
            source_model="facebook/universal-brain-{xtiny,tiny,small,base} (hybrid raw+up_proj)",
        )

    ops = [
        extract_brain_operator(
            m,
            mode=mode,
            use_up_proj=use_up_proj,
            spectral_cap=spectral_cap,
            top_k=top_k,
            signed=signed,
        )
        for m in model_ids
    ]
    tag = "up_proj" if use_up_proj else mode
    return fuse_operators(
        ops,
        weights=weights,
        spectral_cap=spectral_cap,
        top_k=top_k,
        signed=signed,
        source_model=f"facebook/universal-brain-{{xtiny,tiny,small,base}} ({tag})",
    )
