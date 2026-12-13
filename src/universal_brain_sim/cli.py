"""Command-line interface for universal-brain-sim (zero-SGD simulator extraction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .controls import random_operator, shuffled_operator, size_only_operator
from .dynamics import ReferenceBrain
from .extract import extract_brain_operator
from .operator import BrainOperator
from .torch_brain import verify_torch_replay
from .validation import summarize_operator


def _cmd_extract(args: argparse.Namespace) -> int:
    op = extract_brain_operator(
        args.model,
        mode=args.mode,
        spectral_cap=args.spectral_cap,
        top_k=args.top_k,
    )
    out = op.save(args.out)
    print(f"Saved {op.n_regions}x{op.n_regions} operator (mode={op.mode}, ||A||_2={op.operator_norm:.4f}) to {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    op = BrainOperator.load(args.operator)
    ref = ReferenceBrain(op.operator)
    rng = np.random.default_rng(0)
    probes = [rng.normal(0.0, 1.0, size=op.n_regions) for _ in range(4)]

    gate = verify_torch_replay(ref, probes, steps=16)
    gate_hill = verify_torch_replay(
        ReferenceBrain(op.operator, leak=0.5, nonlinearity="hill", hill_scale=1.0),
        probes,
        steps=16,
    )
    report = {
        "trace_gate_linear": gate,
        "trace_gate_hill": gate_hill,
        "arms": {
            "real_dense": summarize_operator(op),
            "real_sparse_k16": summarize_operator(op.with_operator(top_k=16)),
            "control_size_only": summarize_operator(size_only_operator(op)),
            "control_shuffled": summarize_operator(shuffled_operator(op, seed=0)),
            "control_random": summarize_operator(random_operator(op, seed=0)),
        },
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote validation report to {args.out}")
    else:
        print(text)
    return 0


def _cmd_stimulate(args: argparse.Namespace) -> int:
    op = BrainOperator.load(args.operator)
    brain = ReferenceBrain(op.operator, leak=args.leak, nonlinearity=args.nonlinearity)
    trace = brain.stimulate(args.region, amplitude=args.amplitude, steps=args.steps)
    final = trace[-1]
    order = np.argsort(np.abs(final))[::-1][: args.top]
    payload = {
        "stimulated_region": args.region,
        "amplitude": args.amplitude,
        "steps": args.steps,
        "top_responders": [
            {"region": int(i), "response": float(final[i])} for i in order
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="universal-brain-sim",
        description="Program-As-Weights neural dynamics simulator for facebook/universal-brain-base.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract compact .npz operator from frozen checkpoint.")
    p_ext.add_argument("--model", default="facebook/universal-brain-base")
    p_ext.add_argument("--mode", choices=["off_diag", "trace_norm", "raw"], default="off_diag")
    p_ext.add_argument("--spectral-cap", type=float, default=0.85)
    p_ext.add_argument("--top-k", type=int, default=None)
    p_ext.add_argument("--out", default="data/universal_brain_base_connectome.npz")
    p_ext.set_defaults(func=_cmd_extract)

    p_val = sub.add_parser("validate", help="Run fail-closed trace gate and neuroanatomy/control suite.")
    p_val.add_argument("--operator", default="data/universal_brain_base_connectome.npz")
    p_val.add_argument("--out", default=None)
    p_val.set_defaults(func=_cmd_validate)

    p_stim = sub.add_parser("stimulate", help="Simulate focal stimulation of a brain parcel.")
    p_stim.add_argument("--operator", default="data/universal_brain_base_connectome.npz")
    p_stim.add_argument("--region", type=int, required=True)
    p_stim.add_argument("--amplitude", type=float, default=1.0)
    p_stim.add_argument("--steps", type=int, default=32)
    p_stim.add_argument("--leak", type=float, default=0.0)
    p_stim.add_argument("--nonlinearity", choices=["linear", "tanh", "hill"], default="linear")
    p_stim.add_argument("--top", type=int, default=10)
    p_stim.set_defaults(func=_cmd_stimulate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
