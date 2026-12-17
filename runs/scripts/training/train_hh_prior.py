"""Hodgkin-Huxley stage 1: the prior flow on z, the cell parameters in the space where their prior is exactly N(0, I)
(flow_bed.hh). It needs no simulations and does not depend on the current range, so one prior serves every posterior.
Optimiser and one-cycle schedule: flow_bed.lf.training.train.
--config file.yaml sets the defaults of the arguments (runs/configs/hh/prior.yaml).

    python runs/scripts/training/train_hh_prior.py --config runs/configs/hh/prior.yaml --out checkpoints/hh_runs/prior/prior.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flow_bed.config import parse_args
from flow_bed.hh import theta_to_z
from flow_bed.lf.training import train
from flow_bed.models import PriorFlowModel
from flow_bed.simulators import hh


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--steps-per-epoch", type=int, default=1000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=1)
    args = parse_args(p)
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    cfg = {**vars(args), "out": str(args.out), "model": "hh"}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    prior = PriorFlowModel(hh.DIM, hidden_dims=args.hidden_dims, activation="silu").to(dev)
    total = args.epochs * args.steps_per_epoch if args.max_steps is None else args.max_steps
    train("prior", list(prior.parameters()),
          lambda step: prior.shared_step(theta_to_z(hh.sample_prior(args.batch, device=dev))), total, args.lr,
          args.steps_per_epoch)
    torch.save({"config": cfg, "prior": prior.state_dict()}, args.out)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
