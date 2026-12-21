"""Hodgkin-Huxley design rules under one flow, on the same held-out cells: random currents, the oracle and policies.

Cells: the first --cells held-out cells of --data, each with 16 stored sweeps at uniformly random currents.
  random   the first q stored sweeps
  oracle   greedy per cell: at each step the stored sweep that raises this cell's BA gain most under the flow. It
           uses the true parameters and the observed outcomes, so no design rule can do this: an upper reference for
           adaptive design, limited to the cell's 16 candidates and scored by the flow itself
  NAME     a policy of train_hh_policy.py (--policies NAME=CKPT ...), rolled out on the same cells with new
           simulations (fixed seeds; the same noise for every policy)
Per rule, in nats after 1..Q sweeps (a policy trained with fewer sweeps is rolled out for its own number):
  BA     E[log q(z_true | h) - log p(z_true)], rk4 with --n-steps steps
  path   our bound with --M flow times per cell and the exact prior velocity; path_learned with the learned one
Both are lower bounds on the expected information gain of random currents and of a policy; not of the oracle, whose
histories were selected with the true parameters. Also the paired differences to random and to the oracle per sweep,
and the mean and the spread across cells of the current of every sweep.
The oracle selects with rk4 and --select-steps steps (the selection is the cost; the reported numbers use --n-steps).

    python runs/scripts/evaluation/eval_hh_designs.py --data checkpoints/hh_runs/r10/data \
        --flow checkpoints/hh_runs/r10/tc_b256_k32/flow.pt --policies final_invb=checkpoints/.../final_invb_....pt \
        --out-json checkpoints/hh_runs/r10/tc_b256_k32/eval_designs.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from flow_bed.hh import (
    FixedDesign,
    ba_gain,
    data_range,
    eps_of,
    load_flow,
    load_split,
    network_input,
    oracle_sweeps,
    path_bound,
    rollout,
    theta_to_z,
)
from flow_bed.models import PosteriorSampler
from flow_bed.models.flow_matching import MLP


def ms(x):
    return {"mean": x.mean().item(), "se": x.std().item() / math.sqrt(x.numel())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--flow", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="folder of make_hh_data.py (its test split is used)")
    p.add_argument("--policies", nargs="*", default=[], help="NAME=CKPT ...")
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--cells", type=int, default=2000)
    p.add_argument("--n-steps", type=int, default=200, help="rk4 steps of the reported BA")
    p.add_argument("--select-steps", type=int, default=50, help="rk4 steps of the oracle's selection")
    p.add_argument("--M", type=int, default=256, help="flow times per cell of the path bound")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()

    prior, guidance, cfg = load_flow(args.flow, dev)
    enc, rng, Q = guidance.encoder, cfg["current_range"], cfg["Q"]
    assert data_range(args.data) == rng, f"{args.flow} is for currents {rng}, the data for {data_range(args.data)}"
    theta, I, y = load_split(args.data, "test", dev, args.cells)
    n = theta.shape[0]
    z, eps, y = theta_to_z(theta), eps_of(I, rng), network_input(y, cfg)
    rows = torch.arange(n, device=dev)[:, None]
    sampler = PosteriorSampler(prior, guidance, solver="rk4", n_steps=args.n_steps, divergence="exact")

    # every rule: the encoded histories after 1..q sweeps and the currents (n, q)
    rules = {}
    with torch.no_grad():
        rules["random"] = ([enc(y[:, :q], eps[:, :q]) for q in range(1, Q + 1)], I[:, :Q])
        if not args.no_oracle:
            select = PosteriorSampler(prior, guidance, solver="rk4", n_steps=args.select_steps, divergence="exact")
            idx = oracle_sweeps(select, guidance, z, y, eps, Q)
            rules["oracle"] = ([enc(y[rows, idx[:, :q]], eps[rows, idx[:, :q]]) for q in range(1, Q + 1)],
                               I[rows, idx])
            print(f"oracle selected ({time.time() - t0:.0f}s)", flush=True)
        nets, sweeps = {}, {}
        for spec in args.policies:
            name, path = spec.split("=", 1)
            ck = torch.load(path, map_location=dev)
            pc = ck["config"]
            assert pc["current_range"] == rng, f"{path} is for currents {pc['current_range']}, the flow for {rng}"
            nets[name] = (FixedDesign(pc["sweeps"]) if pc.get("fixed")
                          else MLP(enc.out_dim, list(pc["policy_hidden_dims"]), 1, "silu")).to(dev)
            nets[name].load_state_dict(ck["policy"])
            sweeps[name] = pc["sweeps"]
        for qs in sorted(set(sweeps.values())):  # one rollout for the policies of each number of sweeps
            group = {k: v for k, v in nets.items() if sweeps[k] == qs}
            ro = rollout(group, enc, cfg, theta, qs, 700_000_000)
            for k in group:
                rules[k] = ([enc.pool(torch.cat(ro[k]["tok"][:q], 1)) for q in range(1, qs + 1)],
                            torch.stack(ro[k]["I"], 1))

    per, res = {}, {"config": {**{k: str(v) for k, v in vars(args).items()}, "current_range": rng}, "rules": {}}
    for name, (hists, cur) in rules.items():
        torch.manual_seed(0)
        per[name] = {"BA": [ba_gain(sampler, z, h) for h in hists],
                     "path": [path_bound(prior, guidance, z, h, args.M) for h in hists],
                     "path_learned": [path_bound(prior, guidance, z, h, args.M, exact_prior=False) for h in hists]}
        res["rules"][name] = {**{k: [ms(v) for v in vs] for k, vs in per[name].items()},
                              "mean_current": cur.mean(0).tolist(), "sd_current_across_cells": cur.std(0).tolist()}
        print(f"{name} scored ({time.time() - t0:.0f}s)", flush=True)
    for name in rules:
        for other in ("random", "oracle"):
            if other in per and name != other:
                res["rules"][name][f"minus_{other}"] = {
                    k: [ms(a - b) for a, b in zip(per[name][k], per[other][k], strict=False)] for k in ("BA", "path")}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=1)

    def line(label, xs, se=True):
        cells = [f"{x['mean']:6.2f} +- {x['se']:.2f}" if se else f"{x:6.2f}        " for x in xs]
        print(f"  {label:28s}" + "  ".join(cells), flush=True)

    print(f"\n=== {args.flow}: currents [{rng[0]:g}, {rng[1]:g}], {n} cells, nats after 1..{Q} sweeps ===")
    for name, e in res["rules"].items():
        print(name)
        for k in ("BA", "path", "path_learned"):
            line(k, e[k])
        for other in ("random", "oracle"):
            if f"minus_{other}" in e:
                for k in ("BA", "path"):
                    line(f"{k} minus {other}", e[f"minus_{other}"][k])
        line("mean current", e["mean_current"], se=False)
        line("sd of current across cells", e["sd_current_across_cells"], se=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
