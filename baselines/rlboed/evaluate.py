"""Evaluate a trained RL-BOED policy (baselines/rlboed/train.py) with sPCE and sNMC: the EIG lower and upper bounds
with L contrastive prior samples, mean +- standard error over n_rollout rollouts, for one or more rollout lengths T,
with the stochastic policy (as RL-BOED deploys it) or the deterministic one (tanh of the mean).

    .venv/bin/python -m baselines.rlboed.evaluate --config baselines/rlboed/configs/pk_eval.yaml
"""

from __future__ import annotations

import json

import torch

from baselines.idad.train import make_sim
from baselines.rlboed.schemas import RLBOEDEvalConfig
from baselines.rlboed.train import build, evaluate
from flow_bed.config import parse_config


def load(ckpt, device: torch.device):
    """(sim, policy in eval mode, checkpoint config) from a baselines/rlboed/train.py checkpoint."""
    ck = torch.load(ckpt, map_location=device)
    sim = make_sim(ck["config"], device)
    policy, _ = build(ck["config"], sim, device)
    policy.load_state_dict(ck["policy"])
    return sim, policy.eval(), ck["config"]


def main(argv: list[str] | None = None) -> None:
    args = parse_config(RLBOEDEvalConfig, argv, description=__doc__.split("\n")[0])
    dev = torch.device(args.device)
    sim, policy, cfg = load(args.ckpt, dev)
    results = {}
    for T in args.T or [cfg["T"]]:
        m = evaluate(
            sim,
            policy,
            T=T,
            batch=args.n_rollout,
            L=args.L,
            seed=args.seed,
            device=dev,
            deterministic=args.deterministic,
        )
        results[T] = m
        print(
            f"T = {T:3d}  sPCE {m['spce']:.4f} +- {m['spce_se']:.4f}  sNMC {m['snmc']:.4f} +- {m['snmc_se']:.4f}",
            flush=True,
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "ckpt": str(args.ckpt),
                    "deterministic": args.deterministic,
                    "L": args.L,
                    "n_rollout": args.n_rollout,
                    "seed": args.seed,
                    "results": results,
                },
                indent=2,
            )
        )
        print(f"wrote {args.out_json}")


if __name__ == "__main__":
    main()
