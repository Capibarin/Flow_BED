"""Evaluate a trained iDAD / DAD design network (baselines/idad/train.py) with sPCE and sNMC: the EIG lower and upper
bounds with L contrastive prior samples and the simulator's likelihood, mean +- standard error over n_rollout
rollouts, for one or more rollout lengths T (iDAD's eval_sPCE.py; a T other than the trained one runs the network
past its training horizon, as iDAD's --num-experiments-to-perform).

    .venv/bin/python -m baselines.idad.evaluate --config baselines/idad/configs/pk_eval.yaml
"""

from __future__ import annotations

import json

import torch

from baselines.idad.schemas import IDADEvalConfig
from baselines.idad.train import build, evaluate, make_sim
from flow_bed.config import ConfigError, parse_config


def main(argv: list[str] | None = None) -> None:
    args = parse_config(IDADEvalConfig, argv, description=__doc__.split("\n")[0])
    dev = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location=dev)
    cfg = ck["config"]
    sim = make_sim(cfg, dev)
    if not hasattr(sim, "log_likelihood"):
        raise ConfigError(f"{type(sim).__name__} has no likelihood: sPCE / sNMC are not available")
    design_net, critic = build(cfg, sim, dev)
    design_net.load_state_dict(ck["design"])
    if critic is not None:
        critic.load_state_dict(ck["critic"])
    design_net.eval()
    results = {}
    for T in args.T or [cfg["T"]]:
        m = evaluate(
            cfg,
            sim,
            design_net,
            critic,
            T=T,
            batch=args.n_rollout,
            L=args.L,
            seed=args.seed,
            device=dev,
        )
        results[T] = m
        print(
            f"T = {T:3d}  sPCE {m['spce']:.4f} +- {m['spce_se']:.4f}  sNMC {m['snmc']:.4f} +- {m['snmc_se']:.4f}"
            + (f"  critic bound {m['critic_bound']:.4f}" if "critic_bound" in m else ""),
            flush=True,
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "ckpt": str(args.ckpt),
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
