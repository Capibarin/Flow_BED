"""PK benchmark: sPCE / sNMC of flow_bed PK policies and the iDAD / DAD / RL-BOED baselines on shared rollouts.

Protocol (as the earlier PK comparison, after jadai/cross_eval.py): ``chunks`` x ``batch`` rollouts of T = 5
experiments; in chunk c every policy sees the same theta (seed 1000 + c), the simulator noise is seeded 2000 + c and
the L contrastive samples 4000 + c. Paired differences (and their standard errors) are against the first run of the
first method. Per method: mean +- SD over its seeds (runs) of the per-run sPCE / sNMC and of the paired difference.

Checkpoint kinds: ``fb`` (runs/scripts/training/train_policy.py; the flow checkpoint ``flow_ckpt`` supplies the
encoder and simulator), ``idad`` (baselines/idad/train.py), ``rlboed`` / ``rlboed_det`` (baselines/rlboed/train.py,
stochastic policy as RL-BOED deploys it / tanh of its mean).

Run from the repository root (``baselines`` is not an installed package):
    .venv/bin/python -m runs.scripts.evaluation.benchmark_pk --config runs/configs/pk/benchmark.yaml
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict

from baselines.idad.rollout import rollout as idad_rollout
from baselines.idad.train import build as build_idad
from baselines.rlboed.evaluate import load as load_rlboed
from baselines.rlboed.train import rollout as rlboed_rollout
from flow_bed.config import ScriptConfig, parse_config
from flow_bed.pipeline.builders import build_flow, build_sim, load_policy
from flow_bed.pipeline.policy_loss import contrastive_terms, rollout


class Method(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fb", "idad", "rlboed", "rlboed_det"]
    ckpts: list[Path]  # one per seed


class BenchmarkConfig(ScriptConfig):
    flow_ckpt: Path  # PK flow of the fb policies (and the simulator)
    T: int
    L: int  # contrastive samples of sPCE / sNMC
    chunks: int
    batch: int  # rollouts per chunk
    methods: dict[
        str, Method
    ]  # name -> kind and checkpoints; the first run of the first is the reference
    out_txt: Path | None
    out_json: Path | None
    device: str


def main(argv: list[str] | None = None) -> None:
    args = parse_config(BenchmarkConfig, argv, description=__doc__.split("\n")[0])
    dev = torch.device(args.device)
    ck = torch.load(args.flow_ckpt, map_location=dev, weights_only=False)
    sim = build_sim(ck["config"])
    sim.prepare(dev)
    prior, guidance = build_flow(ck["config"], sim)
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    prior.to(dev).eval()
    guidance.to(dev).eval().requires_grad_(False)

    runs: dict[str, tuple[str, callable]] = {}  # run name -> (method, theta -> (eps, y))
    for name, m in args.methods.items():
        for i, path in enumerate(m.ckpts):
            run = f"{name}[{i}]"
            if m.kind == "fb":
                pk = torch.load(path, map_location=dev, weights_only=False)
                pol = load_policy(pk, guidance, sim).to(dev).eval()
                f = lambda th, pol=pol: rollout(
                    pol, guidance.encoder, sim, th, args.T, return_data=True
                )[1:]
            elif m.kind == "idad":
                pk = torch.load(path, map_location=dev, weights_only=False)
                net, _ = build_idad(pk["config"], sim, dev)
                net.load_state_dict(pk["design"])
                net.eval()
                f = lambda th, net=net: idad_rollout(sim, net, th, args.T)[1:]
            else:
                _, pol, _ = load_rlboed(path, dev)
                det = m.kind == "rlboed_det"
                f = lambda th, pol=pol, det=det: rlboed_rollout(sim, pol, th, args.T, det)
            runs[run] = (name, f)

    res = {k: {"spce": [], "snmc": []} for k in runs}
    with torch.no_grad():
        for c in range(args.chunks):
            torch.manual_seed(1000 + c)
            theta = sim.sample_prior(args.batch, dev)
            for k, (_, f) in runs.items():
                torch.manual_seed(2000 + c)
                eps, y = f(theta)
                torch.manual_seed(4000 + c)
                lo, up = contrastive_terms(sim, theta, eps, y, args.L)
                res[k]["spce"].append(lo)
                res[k]["snmc"].append(up)
            print(f"chunk {c + 1}/{args.chunks} done", flush=True)

    ref = next(iter(runs))
    a = torch.cat(res[ref]["spce"])
    n = len(a)
    per_run, lines = (
        {},
        [f"L = {args.L}, {n} rollouts; diff = paired difference in sPCE vs {ref}", ""],
    )
    for k, (method, _) in runs.items():
        lo, up = torch.cat(res[k]["spce"]), torch.cat(res[k]["snmc"])
        d = lo - a
        per_run[k] = {
            "method": method,
            "spce": lo.mean().item(),
            "spce_se": (lo.std() / math.sqrt(n)).item(),
            "snmc": up.mean().item(),
            "snmc_se": (up.std() / math.sqrt(n)).item(),
            "diff": d.mean().item(),
            "diff_se": (d.std() / math.sqrt(n)).item(),
        }
        r = per_run[k]
        lines.append(
            f"{k:18s} spce {r['spce']:.4f} ± {r['spce_se']:.4f}  snmc {r['snmc']:.4f} ± {r['snmc_se']:.4f}  "
            f"diff {r['diff']:+.4f} ± {r['diff_se']:.4f}"
        )
    lines += ["", "per method: mean ± SD over runs (n runs)"]
    summary = {}
    for name in args.methods:
        rs = [r for r in per_run.values() if r["method"] == name]
        s = {}
        for key in ("spce", "snmc", "diff"):
            v = torch.tensor([r[key] for r in rs], dtype=torch.float64)
            s[key], s[key + "_sd"] = v.mean().item(), (v.std().item() if len(v) > 1 else 0.0)
        s["n_runs"] = len(rs)
        summary[name] = s
        lines.append(
            f"{name:14s} spce {s['spce']:.4f} ± {s['spce_sd']:.4f}  snmc {s['snmc']:.4f} ± {s['snmc_sd']:.4f}  "
            f"diff {s['diff']:+.4f} ± {s['diff_sd']:.4f}  ({len(rs)})"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    if args.out_txt is not None:
        args.out_txt.parent.mkdir(parents=True, exist_ok=True)
        args.out_txt.write_text(text + "\n")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "L": args.L,
                    "n_rollout": n,
                    "reference": ref,
                    "runs": per_run,
                    "methods": summary,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
