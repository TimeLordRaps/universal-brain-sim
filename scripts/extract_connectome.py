"""Extract compact 407-region connectome operator from facebook/universal-brain-base."""

from __future__ import annotations

import argparse

from universal_brain_sim.extract import extract_brain_operator


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="facebook/universal-brain-base")
    p.add_argument("--mode", choices=["off_diag", "trace_norm", "raw"], default="off_diag")
    p.add_argument("--spectral-cap", type=float, default=0.85)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--out", default="data/universal_brain_base_connectome.npz")
    args = p.parse_args()

    op = extract_brain_operator(
        args.model,
        mode=args.mode,
        spectral_cap=args.spectral_cap,
        top_k=args.top_k,
    )
    saved = op.save(args.out)
    print(
        f"Extracted {op.n_regions}x{op.n_regions} operator from {args.model} "
        f"(mode={op.mode}, ||A||_2={op.operator_norm:.4f}) -> {saved}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
