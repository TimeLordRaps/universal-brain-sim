"""Full-trunk TitanTransformer encoder, fail-closed trace gate, and directed Jacobian extraction.

Upgrades universal-brain-sim from a static fMRI input-tokenizer slice to
a recording-conditioned, directed, and cross-modal simulator backed by the
full 12-layer ``TitanTransformer`` in ``facebook/universal-brain-*``.

No external ``universal_brain`` / ``neuraltrain`` package is needed: weights
are loaded directly from ``config.json`` and ``model.safetensors`` and
verified against an independent pure-NumPy reference forward pass before
any neuroscience metric is scored.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .extract import resolve_checkpoint_path


def np_rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Pure-NumPy RMSNorm matching ``encoder.*_norm``."""
    xf = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv * w


def _np_silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-x_clip))


def fourier_space_embed_np(
    coords_mm: np.ndarray,
    frequencies: np.ndarray,
    coordinate_scale: float = 5.0,
) -> np.ndarray:
    """3D Fourier spatial embedding matching ``ChannelPositionEmbeddings``.

    Parameters
    ----------
    coords_mm:
        Array of shape ``(N, 3)`` in MNI millimeters (converted internally
        to meters via ``/ 1000.0``).
    frequencies:
        Array of shape ``(F,)`` (``128`` in Universal Brain, giving ``6F = 768``).
    """
    coords_m = np.asarray(coords_mm, dtype=np.float64) / 1000.0
    freq = np.asarray(frequencies, dtype=np.float64)
    phases = 2.0 * math.pi * coordinate_scale * coords_m[:, :, None] * freq[None, None, :]
    # shape (N, 3, F) -> sin and cos -> (N, 6*F)
    sin_p = np.sin(phases).reshape(coords_m.shape[0], -1)
    cos_p = np.cos(phases).reshape(coords_m.shape[0], -1)
    return np.concatenate([sin_p, cos_p], axis=-1)


def fourier_time_embed_np(t_sec: float, omega: np.ndarray) -> np.ndarray:
    """1D Fourier time embedding ``(2 * len(omega),)``."""
    w = np.asarray(omega, dtype=np.float64)
    phases = w * float(t_sec)
    return np.concatenate([np.sin(phases), np.cos(phases)], axis=-1)


class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", weight.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(up_dtype)
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class _TitanBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w3: torch.Tensor,
        attn_norm_w: torch.Tensor,
        ffn_norm_w: torch.Tensor,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = wq.shape[0] // self.n_heads
        self.attention_norm = _RMSNorm(attn_norm_w, eps=eps)
        self.ffn_norm = _RMSNorm(ffn_norm_w, eps=eps)
        for name, t in [
            ("wq", wq),
            ("wk", wk),
            ("wv", wv),
            ("wo", wo),
            ("w1", w1),
            ("w2", w2),
            ("w3", w3),
        ]:
            self.register_buffer(name, t.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.attention_norm(x)
        q = F.linear(h, self.wq).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(h, self.wk).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = F.linear(h, self.wv).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        # Explicit scaled dot-product attention so PyTorch & NumPy align tightly
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        sm_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        probs = torch.softmax(scores.to(sm_dtype), dim=-1).to(q.dtype)
        attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, s, d)
        x = x + F.linear(attn, self.wo)

        hf = self.ffn_norm(x)
        gate = F.silu(F.linear(hf, self.w1)) * F.linear(hf, self.w3)
        x = x + F.linear(gate, self.w2)
        return x


class UniversalBrainEncoder(nn.Module):
    """Frozen standalone Universal Brain encoder (fMRI + cross-modal TitanTransformer)."""

    def __init__(
        self,
        *,
        dim: int,
        n_heads: int,
        register_tokens: torch.Tensor,
        layers: list[_TitanBlock],
        norm_weight: torch.Tensor,
        fmri_parcel_mean_w: torch.Tensor,
        fmri_bias: torch.Tensor,
        fmri_up_weight: torch.Tensor,
        fmri_mod_embed: torch.Tensor,
        fmri_space_freqs: torch.Tensor,
        fmri_time_omega: torch.Tensor,
        modality_embeds: dict[str, torch.Tensor] | None = None,
        modality_space_freqs: dict[str, torch.Tensor] | None = None,
        modality_time_omegas: dict[str, torch.Tensor] | None = None,
        coordinate_scale: float = 5.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.coordinate_scale = float(coordinate_scale)
        self.eps = float(eps)
        self.n_register = int(register_tokens.shape[0])

        self.register_buffer("register_tokens", register_tokens.clone())
        self.layers = nn.ModuleList(layers)
        self.norm = _RMSNorm(norm_weight, eps=eps)
        self.register_buffer("fmri_parcel_mean_w", fmri_parcel_mean_w.clone())
        self.register_buffer("fmri_bias", fmri_bias.clone())
        self.register_buffer("fmri_up_weight", fmri_up_weight.clone())
        self.register_buffer("fmri_mod_embed", fmri_mod_embed.clone())
        self.register_buffer("fmri_space_freqs", fmri_space_freqs.clone())
        self.register_buffer("fmri_time_omega", fmri_time_omega.clone())

        self.modality_names = sorted((modality_embeds or {}).keys())
        for mod, t in (modality_embeds or {}).items():
            self.register_buffer(f"mod_embed_{mod}", t.clone())
        for mod, t in (modality_space_freqs or {}).items():
            self.register_buffer(f"mod_freq_{mod}", t.clone())
        for mod, t in (modality_time_omegas or {}).items():
            self.register_buffer(f"mod_omega_{mod}", t.clone())

    @classmethod
    def from_weights(
        cls,
        *,
        dim: int,
        n_heads: int,
        depth: int,
        tensors: dict[str, np.ndarray],
        coordinate_scale: float = 5.0,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "UniversalBrainEncoder":
        def _t(key: str) -> torch.Tensor:
            return torch.as_tensor(tensors[key], dtype=dtype, device=device)

        layers = []
        for i in range(depth):
            p = f"encoder.layers.{i}."
            layers.append(
                _TitanBlock(
                    n_heads=n_heads,
                    wq=_t(p + "attention.wq.weight"),
                    wk=_t(p + "attention.wk.weight"),
                    wv=_t(p + "attention.wv.weight"),
                    wo=_t(p + "attention.wo.weight"),
                    w1=_t(p + "feed_forward.w1.weight"),
                    w2=_t(p + "feed_forward.w2.weight"),
                    w3=_t(p + "feed_forward.w3.weight"),
                    attn_norm_w=_t(p + "attention_norm.weight"),
                    ffn_norm_w=_t(p + "ffn_norm.weight"),
                )
            )

        w_fmri = _t("tokenizers.fmri.input_proj.module.weight")  # (N_parcels, V, 64)
        # Mean vertex projection per parcel: (N_parcels, 64), scaled by sqrt(V) or mean
        parcel_mean_w = w_fmri.mean(dim=1)

        mod_embeds, mod_freqs, mod_omegas = {}, {}, {}
        for mod in ("eeg", "meg", "ieeg", "fmri", "fnirs"):
            ek = f"tokenizers.{mod}.encoder_modality_embed"
            if ek in tensors:
                mod_embeds[mod] = _t(ek)
            for fk in (
                f"tokenizers.{mod}.encoder_pos_embeds.space.frequencies",
                f"tokenizers.{mod}.encoder_pos_embeds.space.positions.frequencies",
            ):
                if fk in tensors:
                    mod_freqs[mod] = _t(fk)
                    break
            ok = f"tokenizers.{mod}.encoder_pos_embeds.time.omega"
            if ok in tensors:
                mod_omegas[mod] = _t(ok)

        return cls(
            dim=dim,
            n_heads=n_heads,
            register_tokens=_t("register_tokens"),
            layers=layers,
            norm_weight=_t("encoder.norm.weight"),
            fmri_parcel_mean_w=parcel_mean_w,
            fmri_bias=_t("tokenizers.fmri.input_proj.module.bias"),
            fmri_up_weight=_t("tokenizers.fmri.input_proj.module.up.weight"),
            fmri_mod_embed=_t("tokenizers.fmri.encoder_modality_embed"),
            fmri_space_freqs=_t("tokenizers.fmri.encoder_pos_embeds.space.frequencies"),
            fmri_time_omega=_t("tokenizers.fmri.encoder_pos_embeds.time.omega"),
            modality_embeds=mod_embeds,
            modality_space_freqs=mod_freqs,
            modality_time_omegas=mod_omegas,
            coordinate_scale=coordinate_scale,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | Path = "facebook/universal-brain-base",
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "UniversalBrainEncoder":
        from safetensors import safe_open

        ckpt_dir = resolve_checkpoint_path(model_id_or_dir)
        if ckpt_dir.is_file():
            ckpt_dir = ckpt_dir.parent
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        bmc = cfg["brain_model_config"]
        enc_cfg = bmc["encoder"]
        dim = int(bmc["encoder_dim"])
        n_heads = int(enc_cfg["heads"])
        depth = int(enc_cfg["depth"])
        coord_scale = float(
            bmc["tokenizers"]["fmri"]["patchifiers"]["space"]["pos_embed"]["coordinate_scale"]
        )

        st_path = ckpt_dir / "model.safetensors"
        tensors: dict[str, np.ndarray] = {}
        with safe_open(str(st_path), framework="np") as f:
            for k in f.keys():
                if k.startswith(("encoder.", "register_tokens", "tokenizers.")):
                    tensors[k] = f.get_tensor(k)
        return cls.from_weights(
            dim=dim,
            n_heads=n_heads,
            depth=depth,
            tensors=tensors,
            coordinate_scale=coord_scale,
            dtype=dtype,
            device=device,
        )

    def embed_fmri_activity(
        self,
        x_parcel: torch.Tensor,
        centroids_mm: np.ndarray | torch.Tensor | None = None,
        t_sec: float = 1.0,
        n_parcels: int | None = None,
    ) -> torch.Tensor:
        """Tokenize scalar parcel activity ``(B, N)`` into ``(B, N, D)``."""
        if x_parcel.ndim != 2:
            raise ValueError(f"x_parcel must be 2D (B, N), got {tuple(x_parcel.shape)}")
        b, n = x_parcel.shape
        n_use = n if n_parcels is None else int(n_parcels)
        w = self.fmri_parcel_mean_w[:n_use]  # (N, 64)
        bias = self.fmri_bias[:n_use]  # (N, 64)
        # (B, N, 64)
        bottleneck = x_parcel.unsqueeze(-1) * w.unsqueeze(0) + bias.unsqueeze(0)
        tokens = F.linear(bottleneck, self.fmri_up_weight) + self.fmri_mod_embed

        if centroids_mm is not None:
            c_np = np.asarray(centroids_mm, dtype=np.float64)
            sp = fourier_space_embed_np(
                c_np[:n_use],
                self.fmri_space_freqs.detach().cpu().numpy(),
                coordinate_scale=self.coordinate_scale,
            )
            tokens = tokens + torch.as_tensor(sp, dtype=tokens.dtype, device=tokens.device).unsqueeze(0)

        tp = fourier_time_embed_np(t_sec, self.fmri_time_omega.detach().cpu().numpy())
        tokens = tokens + torch.as_tensor(tp, dtype=tokens.dtype, device=tokens.device).view(1, 1, -1)
        return tokens

    def forward_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run ``TitanTransformer`` over ``(B, S, D)`` tokens, stripping registers."""
        b = tokens.shape[0]
        regs = self.register_tokens.unsqueeze(0).expand(b, -1, -1)
        x = torch.cat([regs, tokens], dim=1)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x[:, self.n_register:, :]

    def forward_fmri(
        self,
        x_parcel: torch.Tensor,
        centroids_mm: np.ndarray | torch.Tensor | None = None,
        t_sec: float = 1.0,
    ) -> torch.Tensor:
        tokens = self.embed_fmri_activity(x_parcel, centroids_mm=centroids_mm, t_sec=t_sec)
        return self.forward_tokens(tokens)


def numpy_encoder_forward(encoder: UniversalBrainEncoder, tokens: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy reference forward of ``UniversalBrainEncoder.forward_tokens``."""
    tok = np.asarray(tokens, dtype=np.float64)
    b = tok.shape[0]
    regs = encoder.register_tokens.detach().cpu().numpy().astype(np.float64)
    x = np.concatenate([np.broadcast_to(regs[None, :, :], (b, regs.shape[0], regs.shape[1])).copy(), tok], axis=1)

    for layer in encoder.layers:
        n_heads = layer.n_heads
        hd = layer.head_dim
        eps = layer.attention_norm.eps
        an_w = layer.attention_norm.weight.detach().cpu().numpy().astype(np.float64)
        fn_w = layer.ffn_norm.weight.detach().cpu().numpy().astype(np.float64)
        wq = layer.wq.detach().cpu().numpy().astype(np.float64)
        wk = layer.wk.detach().cpu().numpy().astype(np.float64)
        wv = layer.wv.detach().cpu().numpy().astype(np.float64)
        wo = layer.wo.detach().cpu().numpy().astype(np.float64)
        w1 = layer.w1.detach().cpu().numpy().astype(np.float64)
        w2 = layer.w2.detach().cpu().numpy().astype(np.float64)
        w3 = layer.w3.detach().cpu().numpy().astype(np.float64)

        h = np_rms_norm(x, an_w, eps=eps)
        bs, seq, dim = h.shape
        q = (h @ wq.T).reshape(bs, seq, n_heads, hd).transpose(0, 2, 1, 3)
        k = (h @ wk.T).reshape(bs, seq, n_heads, hd).transpose(0, 2, 1, 3)
        v = (h @ wv.T).reshape(bs, seq, n_heads, hd).transpose(0, 2, 1, 3)
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(hd)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        attn = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(bs, seq, dim)
        x = x + (attn @ wo.T)

        hf = np_rms_norm(x, fn_w, eps=eps)
        gate = _np_silu(hf @ w1.T) * (hf @ w3.T)
        x = x + (gate @ w2.T)

    nw = encoder.norm.weight.detach().cpu().numpy().astype(np.float64)
    x = np_rms_norm(x, nw, eps=encoder.norm.eps)
    return x[:, encoder.n_register:, :]


def verify_encoder_replay(
    encoder: UniversalBrainEncoder,
    probe_tokens: np.ndarray,
    *,
    rel_tol: float = 1e-4,
    corr_tol: float = 0.9999,
) -> dict[str, float | bool]:
    """Fail-closed trace gate: ``UniversalBrainEncoder.forward_tokens`` vs pure-NumPy spec."""
    tok_np = np.asarray(probe_tokens, dtype=np.float64)
    ref = numpy_encoder_forward(encoder, tok_np)
    dev = encoder.norm.weight.device
    dt = encoder.norm.weight.dtype
    with torch.no_grad():
        got = encoder.forward_tokens(torch.as_tensor(tok_np, dtype=dt, device=dev)).detach().cpu().numpy()

    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(got))):
        raise RuntimeError("UniversalBrainEncoder failed trace gate: non-finite values")
    max_rel = float(np.max(np.abs(got - ref)) / max(1.0, float(np.max(np.abs(ref)))))
    corr = 1.0 if np.allclose(got, ref) else float(np.corrcoef(got.ravel(), ref.ravel())[0, 1])
    ok = max_rel < rel_tol and corr > corr_tol
    if not ok:
        raise RuntimeError(
            f"UniversalBrainEncoder failed trace gate: rel_err={max_rel:.3e} (tol {rel_tol}), corr={corr:.6f}"
        )
    return {"passed": True, "max_relative_error": max_rel, "min_correlation": corr}


def extract_directed_jacobian(
    encoder: UniversalBrainEncoder,
    x0: np.ndarray,
    *,
    centroids_mm: np.ndarray | None = None,
    eps: float = 1e-2,
    t_sec: float = 1.0,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a state-conditioned, asymmetric effective connectome ``J(x0)``.

    Perturbs each source parcel ``j`` around recording state ``x0`` via central
    finite differences through the full ``TitanTransformer`` trunk, and projects
    each target parcel ``i``'s response onto its self-perturbation tangent vector
    ``e_i = dh_i/dx_i / ||dh_i/dx_i||``.

    Returns
    -------
    J:
        Asymmetric ``(N, N)`` matrix (``J[i, j]`` = drive from source ``j`` to
        target ``i``), zero diagonal.
    self_gains:
        ``(N,)`` magnitudes ``||dh_i/dx_i||`` per parcel.
    """
    x0_arr = np.asarray(x0, dtype=np.float64).ravel()
    n = len(x0_arr)
    dev = encoder.norm.weight.device
    dt = encoder.norm.weight.dtype

    # Build 2*N perturbations: [+eps*e_j, -eps*e_j]
    eye = np.eye(n, dtype=np.float64) * eps
    x_plus = x0_arr[None, :] + eye
    x_minus = x0_arr[None, :] - eye
    x_all = np.concatenate([x_plus, x_minus], axis=0)  # (2N, N)

    outs = []
    with torch.no_grad():
        for start in range(0, 2 * n, batch_size):
            xb = torch.as_tensor(x_all[start:start + batch_size], dtype=dt, device=dev)
            hb = encoder.forward_fmri(xb, centroids_mm=centroids_mm, t_sec=t_sec)
            outs.append(hb.detach().float().cpu().numpy())
    h_all = np.concatenate(outs, axis=0)  # (2N, N, D)
    dh = (h_all[:n] - h_all[n:]) / (2.0 * eps)  # (N_src j, N_tgt i, D)

    # Self-perturbation vectors e_i = dh[i, i, :] / ||dh[i, i, :]||
    self_vecs = dh[np.arange(n), np.arange(n), :]  # (N, D)
    self_gains = np.linalg.norm(self_vecs, axis=-1)  # (N,)
    unit_self = self_vecs / np.maximum(self_gains[:, None], 1e-12)

    # J[i, j] = <dh[j, i, :], unit_self[i, :]>
    jac = np.einsum("jid,id->ij", dh, unit_self)
    np.fill_diagonal(jac, 0.0)
    return jac.astype(np.float64), self_gains.astype(np.float64)


def probe_crossmodal_coupling(
    encoder: UniversalBrainEncoder,
    sensor_coords_mm: np.ndarray,
    fmri_centroids_mm: np.ndarray,
    *,
    modality: str = "eeg",
    x0_fmri: np.ndarray | None = None,
    eps: float = 0.25,
    t_sec: float = 1.0,
) -> np.ndarray:
    """Measure cross-modal coupling from ``S`` external modality sensors to ``N`` fMRI parcels.

    Places ``S`` sensor tokens (positioned at ``sensor_coords_mm`` with the
    modality's ``encoder_modality_embed`` + spatial/temporal Fourier embeddings)
    together with ``N`` fMRI parcel tokens inside the shared ``TitanTransformer``.
    Returns ``(N_fmri, S_sensors)`` coupling matrix projected onto fMRI self-directions.
    """
    mod = modality.lower()
    if not hasattr(encoder, f"mod_embed_{mod}"):
        raise ValueError(f"encoder does not carry modality embeddings for {mod!r}")
    s_coords = np.asarray(sensor_coords_mm, dtype=np.float64)
    f_coords = np.asarray(fmri_centroids_mm, dtype=np.float64)
    n_fmri = len(f_coords)
    n_sens = len(s_coords)
    dev = encoder.norm.weight.device
    dt = encoder.norm.weight.dtype

    x0 = np.zeros(n_fmri, dtype=np.float64) if x0_fmri is None else np.asarray(x0_fmri, dtype=np.float64)
    with torch.no_grad():
        fmri_tok = encoder.embed_fmri_activity(
            torch.as_tensor(x0[None, :], dtype=dt, device=dev),
            centroids_mm=f_coords,
            t_sec=t_sec,
            n_parcels=n_fmri,
        )[0]  # (N_fmri, D)

        mod_emb = getattr(encoder, f"mod_embed_{mod}")
        freqs = getattr(encoder, f"mod_freq_{mod}", encoder.fmri_space_freqs).detach().cpu().numpy()
        omega = getattr(encoder, f"mod_omega_{mod}", encoder.fmri_time_omega).detach().cpu().numpy()
        sp = fourier_space_embed_np(s_coords, freqs, coordinate_scale=encoder.coordinate_scale)
        tp = fourier_time_embed_np(t_sec, omega)
        sens_base = (
            mod_emb.unsqueeze(0)
            + torch.as_tensor(sp, dtype=dt, device=dev)
            + torch.as_tensor(tp, dtype=dt, device=dev).unsqueeze(0)
        )  # (S, D)

        # Reference self-directions for fMRI parcels (in joint context)
        base_seq = torch.cat([fmri_tok, sens_base], dim=0).unsqueeze(0)  # (1, N+S, D)
        # Estimate unit direction along fmri self-sensitivity using fmri Jacobian
        _, _ = None, None
        fmri_eye = torch.eye(n_fmri, dtype=dt, device=dev) * 1e-2
        fmri_p = encoder.embed_fmri_activity(
            torch.as_tensor(x0[None, :], dtype=dt, device=dev) + fmri_eye,
            centroids_mm=f_coords,
            t_sec=t_sec,
            n_parcels=n_fmri,
        )
        fmri_m = encoder.embed_fmri_activity(
            torch.as_tensor(x0[None, :], dtype=dt, device=dev) - fmri_eye,
            centroids_mm=f_coords,
            t_sec=t_sec,
            n_parcels=n_fmri,
        )
        sens_exp = sens_base.unsqueeze(0).expand(n_fmri, -1, -1)
        out_fp = encoder.forward_tokens(torch.cat([fmri_p, sens_exp], dim=1))[:, :n_fmri, :]
        out_fm = encoder.forward_tokens(torch.cat([fmri_m, sens_exp], dim=1))[:, :n_fmri, :]
        self_vecs = (out_fp - out_fm)[torch.arange(n_fmri), torch.arange(n_fmri), :] / (2.0 * 1e-2)
        unit_self = self_vecs / self_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        # Perturb each sensor token along a unit probe direction (modality embedding axis)
        probe_dir = mod_emb / mod_emb.norm().clamp(min=1e-12)
        seqs_p = base_seq.expand(n_sens, -1, -1).clone()
        seqs_m = base_seq.expand(n_sens, -1, -1).clone()
        idx_s = torch.arange(n_sens, device=dev)
        seqs_p[idx_s, n_fmri + idx_s, :] += eps * probe_dir
        seqs_m[idx_s, n_fmri + idx_s, :] -= eps * probe_dir
        out_sp = encoder.forward_tokens(seqs_p)[:, :n_fmri, :]
        out_sm = encoder.forward_tokens(seqs_m)[:, :n_fmri, :]
        dh_sens = (out_sp - out_sm) / (2.0 * eps)  # (S, N_fmri, D)
        coup = torch.einsum("snd,nd->ns", dh_sens.float(), unit_self.float())
        return coup.detach().cpu().numpy().astype(np.float64)
