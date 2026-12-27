"""iDAD baseline (Ivanova et al. 2021, arXiv:2111.02329): a design network trained jointly with a critic on an
InfoNCE or NWJ lower bound of the EIG of T adaptive experiments, by backpropagating through the (reparametrised)
simulator. No likelihood is used in training; ``mi_estimator: spce`` gives the explicit-likelihood DAD baseline.

A port of github.com/desi-ivanova/idad (``pharmacokinetic.py``) to plain PyTorch on the flow_bed simulators
(networks in ``baselines.idad.networks``, rollouts and bounds in ``baselines.idad.rollout``). As in iDAD:
- batch B rollouts of theta ~ prior; the separable critic scores all B x B (history, theta) pairs, so InfoNCE / NWJ
  use B - 1 contrastive samples;
- the first ``critic_warmup_frac`` of the steps train only the critic, on random designs u ~ U(-r, r);
- Adam (one optimiser per network, same lr), no gradient clipping; every ``anneal_every`` steps the bound on a fresh
  batch (no gradients) drives ReduceLROnPlateau(factor gamma, patience) of each network (the design network's only
  after the warm-up).
The final network is the result (no checkpoint selection: the likelihood-based sPCE / sNMC would not be available to
an implicit method); sPCE / sNMC with the simulator's likelihood are logged for comparison, on fixed validation
rollouts drawn as in flow_bed.pipeline.policy_eval (same theta as train_policy.py's evaluation for equal seed, batch
and device).

    .venv/bin/python -m baselines.idad.train --config baselines/idad/configs/pk_infonce.yaml
"""

from __future__ import annotations

import csv
import math
import time

import torch

from baselines.idad.networks import build_critic, build_design_net
from baselines.idad.rollout import mi_bound, rollout
from baselines.idad.schemas import IDADConfig
from flow_bed.config import ConfigError, parse_config
from flow_bed.pipeline.builders import build_sim
from flow_bed.pipeline.policy_eval import contrastive_bounds


def make_sim(cfg: dict, device: torch.device):
    sim = build_sim({"simulator": cfg["simulator"], **cfg["sim_settings"]})
    sim.prepare(device)
    return sim


def build(cfg: dict, sim, device: torch.device):
    """(design network, critic or None) for the settings ``cfg``."""
    design_net = build_design_net(cfg, sim.eps_dim, sim.y_dim).to(device)
    critic = None
    if cfg["mi_estimator"] != "spce":
        critic = build_critic(cfg, sim.eps_dim, sim.y_dim, sim.dim).to(device)
    return design_net, critic


@torch.no_grad()
def evaluate(
    cfg: dict,
    sim,
    design_net,
    critic,
    *,
    T: int,
    batch: int,
    L: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """sPCE / sNMC (mean and standard error over rollouts) with L contrastive samples, and the critic's bound on
    the same rollouts (if it has one and T is the trained T), on rollouts from a fixed seed."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        theta = sim.sample_prior(batch, device)
        u, eps, y = rollout(sim, design_net, theta, T, net_input=cfg.get("net_input", "u"))
        out: dict[str, float] = {}
        if critic is not None and T == cfg["T"]:
            out["critic_bound"] = mi_bound(cfg, sim, critic, theta, u, eps, y).item()
        if hasattr(sim, "log_likelihood"):
            torch.manual_seed(seed + 3)
            lower, upper = contrastive_bounds(sim, theta, eps, y, L)
            for k, v in (("spce", lower), ("snmc", upper)):
                out[k] = v.mean().item()
                out[k + "_se"] = (v.std() / math.sqrt(len(v))).item()
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_config(IDADConfig, argv, description=__doc__.split("\n")[0])
    if (args.mi_estimator == "spce") != (args.spce_L is not None):
        raise ConfigError("spce_L is set exactly when mi_estimator is spce")
    if args.mi_estimator == "spce" and args.critic_warmup_frac > 0:
        raise ConfigError("mi_estimator spce has no critic to warm up: set critic_warmup_frac: 0")
    cfg = {
        k: (str(v) if k in ("out", "log_csv", "eval_csv", "config") and v is not None else v)
        for k, v in vars(args).items()
    }

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim = make_sim(cfg, dev)
    design_net, critic = build(cfg, sim, dev)
    nets = {"design": design_net, **({"critic": critic} if critic is not None else {})}
    opts = {k: torch.optim.Adam(n.parameters(), lr=args.lr) for k, n in nets.items()}
    scheds = {
        k: torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=args.gamma, patience=args.patience)
        for k, o in opts.items()
    }
    warmup = int(args.critic_warmup_frac * args.num_steps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = eval_file = eval_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        writer.writerow(["step", "bound", "lr_design", "lr_critic", "warmup", "seconds"])
    eval_keys = ["critic_bound", "spce", "spce_se", "snmc", "snmc_se"]
    if args.eval_csv is not None:
        args.eval_csv.parent.mkdir(parents=True, exist_ok=True)
        eval_file = open(args.eval_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["step", *eval_keys, "seconds"])

    def save(step: int, **extra) -> None:
        torch.save(
            {"config": cfg, "step": step, **{k: n.state_dict() for k, n in nets.items()}, **extra},
            args.out,
        )

    def run_eval(step: int) -> dict[str, float]:
        m = evaluate(
            cfg,
            sim,
            design_net,
            critic,
            T=args.T,
            batch=args.eval_batch,
            L=args.eval_L,
            seed=args.seed + 1,
            device=dev,
        )
        if eval_writer is not None:
            eval_writer.writerow(
                [
                    step,
                    *(f"{m[k]:.6g}" if k in m else "" for k in eval_keys),
                    f"{time.time() - t0:.1f}",
                ]
            )
            eval_file.flush()
        print(
            f"[idad-{args.mi_estimator}] eval step {step:6d}  "
            + "  ".join(f"{k} {v:.4f}" for k, v in m.items()),
            flush=True,
        )
        return m

    def step_loss(warm: bool) -> torch.Tensor:
        theta = sim.sample_prior(args.batch, dev)
        u, eps, y = rollout(
            sim,
            design_net,
            theta,
            args.T,
            random_range=args.random_design_range if warm else None,
            net_input=args.net_input,
        )
        return -mi_bound(cfg, sim, critic, theta, u, eps, y)

    t0 = time.time()
    if args.eval_every is not None:
        run_eval(0)
    for step in range(args.num_steps):
        warm = step < warmup
        if step % args.anneal_every == 0:  # plateau check on a fresh batch
            with torch.no_grad():
                plateau_loss = step_loss(warm).item()
            for k, s in scheds.items():
                if k == "critic" or not warm:
                    s.step(plateau_loss)
        loss = step_loss(warm)
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        loss.backward()
        for k, o in opts.items():
            if k == "critic" or not warm:
                o.step()
        if writer is not None:
            lr_c = opts["critic"].param_groups[0]["lr"] if "critic" in opts else ""
            writer.writerow(
                [
                    step,
                    f"{-loss.item():.6g}",
                    f"{opts['design'].param_groups[0]['lr']:.3g}",
                    f"{lr_c:.3g}" if lr_c != "" else "",
                    int(warm),
                    f"{time.time() - t0:.1f}",
                ]
            )
        done = step + 1
        if done % 1000 == 0:
            if log_file is not None:
                log_file.flush()
            print(
                f"[idad-{args.mi_estimator}] step {done:6d}  bound {-loss.item():.4f}{'  (warm-up)' if warm else ''}"
                f"  lr {opts['design'].param_groups[0]['lr']:.2e}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if done % args.ckpt_every == 0:
            save(done)
        if args.eval_every is not None and done % args.eval_every == 0 and done != args.num_steps:
            run_eval(done)

    final = run_eval(args.num_steps)
    save(args.num_steps, eval=final)
    for f in (log_file, eval_file):
        if f is not None:
            f.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
