"""Atmospheric source benchmark: every policy scored by every learned EIG bound, on shared rollouts.

The simulator has no likelihood, so there is no sPCE / sNMC. Policies: flow_bed policies and the iDAD / RL-sCEE
baselines. Bounds, each a lower bound of the EIG of the policy that made the rollouts (nats):
- the frozen flow of ``flow_ckpt`` (``flow_bed.pipeline.policy_eval``): ``j_bound_<prior field>`` for every entry of
  ``prior_fields`` (a lower bound up to the learned prior's error for "learned"), and the plug-in estimates ``eig_j``
  and ``eig_div`` if asked for (``flow_metrics``). A history is the flow encoder's summary of the design rows and
  readings, exactly as in ``policy_loss.rollout``.
- ``scee[i]``: E[log q(theta | h_T)] + H[p(theta)] with the posterior flow q of the i-th RL-sCEE checkpoint of
  ``evaluators.scee`` (baselines/rlboed/train_scee.py).
- ``infonce[i]``: the InfoNCE bound of the critic of the i-th iDAD checkpoint of ``evaluators.infonce``
  (baselines/idad/train.py, ``net_input: design``) on the chunk's ``batch`` rollouts (at most log batch).
Each bound holds for any policy, but is only as tight as its network is accurate on that policy's histories: the flow's
guidance was trained on random sensor trajectories, a posterior and a critic on the histories of their own policy.
The summary therefore splits the baselines' evaluators into the policy's own (same checkpoint) and the others.

Protocol (after benchmark_pk.py): ``chunks`` x ``batch`` rollouts of T readings; in chunk c every policy sees the same
theta (seed 1000 + c), the wind and the noise are seeded 2000 + c (a stochastic policy draws from that stream too, so
only deterministic policies see the same wind) and the flow-time points (theta_0, probes) 3000 + c, on the midpoint
grid of ``n_tau`` flow times as ``evaluate_policy``. Per run: mean +- standard error over the chunk means. Per
method: mean +- SD over its seeds (runs).

Checkpoint kinds: ``fb`` (runs/scripts/training/train_policy.py), ``idad`` (baselines/idad/train.py), ``rlscee`` /
``rlscee_det`` (baselines/rlboed/train_scee.py, the stochastic policy / tanh of its mean), ``random`` (no checkpoint:
the simulator's random sensor trajectories, the designs the flow was trained on).

Run from the repository root (``baselines`` is not an installed package):
    .venv/bin/python -m runs.scripts.evaluation.benchmark_atmos --config runs/configs/atmos/benchmark_incremental.yaml
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict

from baselines.idad.rollout import infonce
from baselines.idad.rollout import rollout as idad_rollout
from baselines.idad.train import build as build_idad
from baselines.rlboed.train_scee import build as build_scee
from baselines.rlboed.train_scee import prior_entropy
from baselines.rlboed.train_scee import rollout as scee_rollout
from flow_bed.config import ConfigError, ScriptConfig, parse_config
from flow_bed.pipeline.builders import build_flow, build_sim, load_policy
from flow_bed.pipeline.policy_loss import (
    divergence_loss,
    flow_time_point,
    j_bound_loss,
    j_loss,
    rollout,
)


class Method(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fb", "idad", "rlscee", "rlscee_det", "random"]
    ckpts: list[Path]  # one per seed; [] for random


class Evaluators(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scee: list[Path]  # RL-sCEE checkpoints whose posterior flow scores the rollouts
    infonce: list[Path]  # iDAD checkpoints whose critic scores the rollouts


class BenchmarkConfig(ScriptConfig):
    flow_ckpt: Path  # the flow that scores every policy (and gives the simulator)
    T: int  # readings per rollout
    prior_fields: list[Literal["learned", "gaussian"]]  # one j_bound each
    flow_metrics: list[Literal["eig_j", "eig_div"]]  # the flow's plug-in estimates
    n_tau: int  # flow times (midpoint grid on [0, 1])
    divergence: Literal["exact", "hutchinson"]  # eig_div
    evaluators: Evaluators
    chunks: int
    batch: int  # rollouts per chunk (and the batch of the InfoNCE bound)
    methods: dict[str, Method]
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
    prior.to(dev).eval().requires_grad_(False)
    guidance.to(dev).eval().requires_grad_(False)
    motion = ck["config"].get("motion")

    def load_baseline(path: Path) -> dict:
        pk = torch.load(path, map_location=dev, weights_only=False)
        cfg = pk["config"]
        if (
            cfg["simulator"] != ck["config"]["simulator"]
            or cfg["sim_settings"].get("motion") != motion
        ):
            raise ConfigError(f"{path} was trained on another simulator than the flow")
        return pk

    # run name -> (method, checkpoint or None, theta -> (eps, y))
    runs: dict[str, tuple[str, Path | None, callable]] = {}
    for name, m in args.methods.items():
        if m.kind == "random":
            if m.ckpts:
                raise ConfigError("random takes no checkpoints")

            def f(th):
                eps = sim.sample_design(len(th), args.T, dev)
                return eps, sim.simulate(th, eps)

            runs[name] = (name, None, f)
            continue
        for i, path in enumerate(m.ckpts):
            if m.kind == "fb":
                pk = torch.load(path, map_location=dev, weights_only=False)
                pol = load_policy(pk, guidance, sim).to(dev).eval()
                f = lambda th, pol=pol: rollout(
                    pol, guidance.encoder, sim, th, args.T, return_data=True
                )[1:]
            elif m.kind == "idad":
                pk = load_baseline(path)
                net, _ = build_idad(pk["config"], sim, dev)
                net.load_state_dict(pk["design"])
                net.eval()
                net_input = pk["config"].get("net_input", "u")
                f = lambda th, net=net, ni=net_input: idad_rollout(
                    sim, net, th, args.T, net_input=ni
                )[1:]
            else:
                pk = load_baseline(path)
                pol = build_scee(pk["config"], sim, dev)[0]
                pol.load_state_dict(pk["policy"])
                pol.eval()
                det = m.kind == "rlscee_det"

                def f(th, pol=pol, det=det, cfg=pk["config"]):
                    hist = scee_rollout(cfg, sim, pol, th, args.T, det)
                    return hist[..., : sim.eps_dim], hist[..., sim.eps_dim :]

            runs[f"{name}[{i}]"] = (name, path, f)

    posteriors, critics = [], []
    for path in args.evaluators.scee:
        pk = load_baseline(path)
        post = build_scee(pk["config"], sim, dev)[2]
        post.load_state_dict(pk["posterior"])
        posteriors.append(post.eval().requires_grad_(False))
    for path in args.evaluators.infonce:
        pk = load_baseline(path)
        if pk["config"].get("net_input", "u") != "design":
            raise ConfigError(
                f"{path}: its critic reads the design network's raw output, not the designs"
            )
        critic = build_idad(pk["config"], sim, dev)[1]
        critic.load_state_dict(pk["critic"])
        critics.append(critic.eval().requires_grad_(False))
    entropy = prior_entropy(sim)

    flow_losses = {f"j_bound_{pf}": pf for pf in args.prior_fields}
    flow_keys = [*flow_losses, *args.flow_metrics]

    def flow_loss(key: str, point, history):
        if key in flow_losses:
            return j_bound_loss(guidance, prior, point, history, prior_field=flow_losses[key])
        if key == "eig_j":
            return j_loss(guidance, prior, point, history)
        return divergence_loss(guidance, point, history, divergence=args.divergence)

    scee_keys = [f"scee[{j}]" for j in range(len(posteriors))]
    infonce_keys = [f"infonce[{j}]" for j in range(len(critics))]
    keys = [*flow_keys, *scee_keys, *infonce_keys]
    taus = (torch.arange(args.n_tau, device=dev) + 0.5) / args.n_tau
    res = {k: {m: [] for m in keys} for k in runs}  # chunk means
    for c in range(args.chunks):
        torch.manual_seed(1000 + c)
        theta = sim.sample_prior(args.batch, dev)
        for k, (_, _, f) in runs.items():
            torch.manual_seed(2000 + c)
            with torch.no_grad():
                eps, y = f(theta)
                history = guidance.encoder.pool(guidance.encoder.tokens(y, eps))
                hist = torch.cat([eps, y], -1)
                for key, post in zip(scee_keys, posteriors, strict=True):
                    res[k][key].append(post.log_prob(theta, hist).mean().item() + entropy)
                for key, critic in zip(infonce_keys, critics, strict=True):
                    res[k][key].append(infonce(critic(theta, eps, y)).item())
            torch.manual_seed(3000 + c)
            sums = dict.fromkeys(flow_keys, 0.0)
            for tau in taus:  # one flow time at a time, as evaluate_policy
                point = flow_time_point(prior, theta, tau.reshape(1))
                for m in flow_keys:
                    sums[m] += flow_loss(m, point, history).item()
            for m in flow_keys:
                res[k][m].append(-sums[m] / args.n_tau)
        print(f"chunk {c + 1}/{args.chunks} done", flush=True)

    n = args.chunks * args.batch
    per_run = {}
    for k, (method, path, _) in runs.items():
        r = {"method": method, "ckpt": None if path is None else str(path)}
        for m in keys:
            v = torch.tensor(res[k][m], dtype=torch.float64)
            r[m] = v.mean().item()
            r[m + "_se"] = (v.std() / math.sqrt(len(v))).item() if len(v) > 1 else 0.0
        # a baseline's evaluators: the policy's own checkpoint and the others
        for fam, paths in (("scee", args.evaluators.scee), ("infonce", args.evaluators.infonce)):
            own = [r[f"{fam}[{j}]"] for j, p in enumerate(paths) if p == path]
            other = [r[f"{fam}[{j}]"] for j, p in enumerate(paths) if p != path]
            r[f"{fam}_own"] = own[0] if own else None
            r[f"{fam}_other"] = sum(other) / len(other) if other else None
        per_run[k] = r

    cols = [*flow_keys, "scee_other", "scee_own", "infonce_other", "infonce_own"]

    def cell(v: float | None, s: float | None = None) -> str:
        if v is None:
            return "      -       "
        return f"{v:.3f}" + (f" ± {s:.3f}" if s is not None else "        ")

    width = max(len(c) for c in cols) + 2
    head = " " * 18 + "".join(f"{c:>{max(width, 16)}s}" for c in cols)
    lines = [
        f"{n} rollouts of T = {args.T} in {args.chunks} chunks of {args.batch}, n_tau = {args.n_tau}; nats",
        "scee / infonce: mean over the evaluators that are (own) / are not (other) the policy's checkpoint",
        "",
        "per run (± standard error over the chunk means, for the flow's bounds)",
        head,
    ]
    for k, r in per_run.items():
        lines.append(
            f"{k:18s}" + "".join(f"{cell(r[c], r.get(c + '_se')):>{max(width, 16)}s}" for c in cols)
        )
    lines += ["", "per method: mean ± SD over runs", head]
    summary = {}
    for name in args.methods:
        rs = [r for r in per_run.values() if r["method"] == name]
        s = {"n_runs": len(rs)}
        for c in [*keys, *cols[len(flow_keys) :]]:
            vals = [r[c] for r in rs if r[c] is not None]
            if not vals:
                s[c], s[c + "_sd"] = None, None
                continue
            v = torch.tensor(vals, dtype=torch.float64)
            s[c], s[c + "_sd"] = v.mean().item(), (v.std().item() if len(v) > 1 else 0.0)
        summary[name] = s
        lines.append(
            f"{name + f' ({len(rs)})':18s}"
            + "".join(f"{cell(s[c], s[c + '_sd']):>{max(width, 16)}s}" for c in cols)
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
                    "flow_ckpt": str(args.flow_ckpt),
                    "T": args.T,
                    "n_tau": args.n_tau,
                    "n_rollout": n,
                    "batch": args.batch,
                    "evaluators": {
                        "scee": [str(p) for p in args.evaluators.scee],
                        "infonce": [str(p) for p in args.evaluators.infonce],
                    },
                    "runs": per_run,
                    "methods": summary,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
