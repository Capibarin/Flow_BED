"""RL-BOED baseline (Blau et al. 2022, arXiv:2202.00821): a design policy trained by REDQ (an ensemble variant of
SAC) on the incremental-sPCE reward of ``baselines.rlboed.env``. Needs the simulator's likelihood (in the reward),
but no gradients through the simulator.

A port of github.com/csiro-mlai/RL-BOED (``Experiments/Adaptive_Source_SAC.py`` with pyro's SAC / REDQ on garage) to
plain PyTorch on the flow_bed simulators:
- each epoch collects ``n_parallel`` episodes of T experiments with the stochastic policy (a fresh theta_0 and L
  contrastive samples per episode) into a FIFO replay buffer; once it holds ``min_buffer_size`` transitions, each
  epoch runs ``grad_steps_per_epoch`` updates on minibatches;
- Q target r + discount (1 - done) (min over a random M-subset of the target Qs at (s', a' ~ pi) - alpha log pi);
  each ensemble member regresses on it (MSE); policy loss alpha log pi - mean_i Q_i; alpha = exp(log_alpha) tuned
  towards ``target_entropy``; target Qs by Polyak averaging with ``polyak_tau``.
The final policy is the result (no checkpoint selection, as in RL-BOED and baselines/idad); sPCE / sNMC of the
stochastic and the deterministic (tanh of the mean) policy are logged on fixed validation rollouts, theta drawn as in
baselines/idad/train.py (same theta for equal seed, batch and device).

    .venv/bin/python -m baselines.rlboed.train --config baselines/rlboed/configs/pk_redq.yaml
"""

from __future__ import annotations

import copy
import csv
import math
import time

import torch
from torch import Tensor

from baselines.idad.train import make_sim
from baselines.rlboed.env import ContrastiveEnv
from baselines.rlboed.networks import QEnsemble, TanhGaussianPolicy
from baselines.rlboed.schemas import RLBOEDConfig
from flow_bed.config import ConfigError, parse_config
from flow_bed.pipeline.policy_eval import contrastive_bounds


def build(cfg: dict, sim, device: torch.device) -> tuple[TanhGaussianPolicy, QEnsemble]:
    if getattr(sim, "design_box", None) is None or not hasattr(sim, "log_likelihood"):
        raise ConfigError(
            f"RL-BOED needs a simulator with a design_box and a likelihood, not {type(sim).__name__}"
        )
    policy = TanhGaussianPolicy(cfg, sim.eps_dim, sim.y_dim).to(device)
    qf = QEnsemble(cfg, sim.eps_dim, sim.y_dim).to(device)
    return policy, qf


@torch.no_grad()
def rollout(
    sim, policy: TanhGaussianPolicy, theta: Tensor, T: int, deterministic: bool
) -> tuple[Tensor, Tensor]:
    """T experiments on theta (B, p): (designs eps (B, T, de), outcomes y (B, T, dy))."""
    hist = theta.new_zeros(len(theta), 0, sim.eps_dim + sim.y_dim)
    eps, ys = [], []
    for _ in range(T):
        a, _ = policy(hist, deterministic=deterministic)
        e = sim.design_box * a
        y = sim.simulate(theta, e[:, None])[:, 0]
        hist = torch.cat([hist, torch.cat([a, y], -1)[:, None]], 1)
        eps.append(e)
        ys.append(y)
    return torch.stack(eps, 1), torch.stack(ys, 1)


@torch.no_grad()
def evaluate(
    sim, policy, *, T: int, batch: int, L: int, seed: int, device: torch.device, deterministic: bool
) -> dict[str, float]:
    """sPCE / sNMC (mean and standard error over rollouts) with L contrastive samples on rollouts from a fixed seed."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        theta = sim.sample_prior(batch, device)
        eps, y = rollout(sim, policy, theta, T, deterministic)
        torch.manual_seed(seed + 3)
        lower, upper = contrastive_bounds(sim, theta, eps, y, L)
    out = {}
    for k, v in (("spce", lower), ("snmc", upper)):
        out[k] = v.mean().item()
        out[k + "_se"] = (v.std() / math.sqrt(len(v))).item()
    return out


class ReplayBuffer:
    """FIFO buffer of transitions. A transition stores the history *after* the step (T entries, padded), the number
    n of entries before it (the state is the first n entries, the next state the first n + 1), the action, the
    reward and whether the episode ended."""

    def __init__(self, capacity: int, T: int, action_dim: int, pair_dim: int, device: torch.device):
        self.hist = torch.zeros(capacity, T, pair_dim, device=device)
        self.n = torch.zeros(capacity, dtype=torch.long, device=device)
        self.action = torch.zeros(capacity, action_dim, device=device)
        self.reward = torch.zeros(capacity, device=device)
        self.done = torch.zeros(capacity, device=device)
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, hist: Tensor, n: int, action: Tensor, reward: Tensor, done: bool) -> None:
        idx = (self.ptr + torch.arange(len(hist), device=hist.device)) % self.capacity
        self.hist[idx], self.n[idx], self.action[idx] = hist, n, action
        self.reward[idx], self.done[idx] = reward, float(done)
        self.ptr = (self.ptr + len(hist)) % self.capacity
        self.size = min(self.capacity, self.size + len(hist))

    def sample(self, k: int) -> tuple[Tensor, ...]:
        idx = torch.randint(self.size, (k,), device=self.hist.device)
        return self.hist[idx], self.n[idx], self.action[idx], self.reward[idx], self.done[idx]


def main(argv: list[str] | None = None) -> None:
    args = parse_config(RLBOEDConfig, argv, description=__doc__.split("\n")[0])
    if not 1 <= args.M <= args.ens_size:
        raise ConfigError("M must be between 1 and ens_size")
    if args.min_buffer_size > args.buffer_capacity or args.minibatch > args.buffer_capacity:
        raise ConfigError("min_buffer_size and minibatch must not exceed buffer_capacity")
    cfg = {
        k: (str(v) if k in ("out", "log_csv", "eval_csv", "config") and v is not None else v)
        for k, v in vars(args).items()
    }

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim = make_sim(cfg, dev)
    policy, qf = build(cfg, sim, dev)
    qf_target = copy.deepcopy(qf).requires_grad_(False)
    log_alpha = torch.tensor(float(args.init_log_alpha), device=dev, requires_grad=True)
    target_entropy = -float(sim.eps_dim) if args.target_entropy is None else args.target_entropy
    pi_opt = torch.optim.Adam(policy.parameters(), lr=args.pi_lr)
    qf_opt = torch.optim.Adam(qf.parameters(), lr=args.qf_lr)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
    env = ContrastiveEnv(sim, args.n_contrastive)
    buffer = ReplayBuffer(args.buffer_capacity, args.T, sim.eps_dim, sim.eps_dim + sim.y_dim, dev)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = eval_file = eval_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        writer.writerow(
            ["epoch", "return", "q_loss", "pi_loss", "alpha", "log_pi", "buffer", "seconds"]
        )
    eval_keys = [
        f"{k}_{m}" for m in ("stoch", "det") for k in ("spce", "spce_se", "snmc", "snmc_se")
    ]
    if args.eval_csv is not None:
        args.eval_csv.parent.mkdir(parents=True, exist_ok=True)
        eval_file = open(args.eval_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["epoch", *eval_keys, "seconds"])

    def save(epoch: int, **extra) -> None:
        torch.save(
            {
                "config": cfg,
                "epoch": epoch,
                "policy": policy.state_dict(),
                "qf": qf.state_dict(),
                "qf_target": qf_target.state_dict(),
                "log_alpha": log_alpha.item(),
                **extra,
            },
            args.out,
        )

    def run_eval(epoch: int) -> dict[str, float]:
        m = {}
        for mode in ("stoch", "det"):
            r = evaluate(
                sim,
                policy,
                T=args.T,
                batch=args.eval_batch,
                L=args.eval_L,
                seed=args.seed + 1,
                device=dev,
                deterministic=mode == "det",
            )
            m.update({f"{k}_{mode}": v for k, v in r.items()})
        if eval_writer is not None:
            eval_writer.writerow(
                [epoch, *(f"{m[k]:.6g}" for k in eval_keys), f"{time.time() - t0:.1f}"]
            )
            eval_file.flush()
        print(
            f"[rlboed] eval epoch {epoch:6d}  "
            + "  ".join(
                f"{k} {m[k]:.4f}" for k in ("spce_stoch", "snmc_stoch", "spce_det", "snmc_det")
            ),
            flush=True,
        )
        return m

    def update() -> tuple[float, float, float]:
        hist, n, a, r, done = buffer.sample(args.minibatch)
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = policy(hist, n + 1)
            q_next = (
                qf_target(hist, n + 1, a2)[torch.randperm(args.ens_size, device=dev)[: args.M]]
                .min(0)
                .values
            )
            target = r + args.discount * (1 - done) * (q_next - alpha * logp2)
        q_loss = (qf(hist, n, a) - target).pow(2).mean(1).sum()
        qf_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        qf_opt.step()

        qf.requires_grad_(False)
        a_new, logp = policy(hist, n)
        pi_loss = (alpha * logp - qf(hist, n, a_new).mean(0)).mean()
        pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_opt.step()
        qf.requires_grad_(True)

        alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
        alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(qf.parameters(), qf_target.parameters(), strict=True):
                pt.lerp_(p, args.polyak_tau)
        return q_loss.item() / args.ens_size, pi_loss.item(), logp.mean().item()

    t0 = time.time()
    if args.eval_every is not None:
        run_eval(0)
    for epoch in range(args.n_epochs):
        # collect n_parallel episodes with the stochastic policy
        env.reset(sim.sample_prior(args.n_parallel, dev))
        hist = torch.zeros(args.n_parallel, args.T, sim.eps_dim + sim.y_dim, device=dev)
        ret = torch.zeros(args.n_parallel, device=dev)
        with torch.no_grad():
            for t in range(args.T):
                a, _ = policy(hist, torch.full((args.n_parallel,), t, device=dev))
                y, r = env.step(sim.design_box * a)
                hist[:, t] = torch.cat([a, y], -1)
                buffer.add(hist.clone(), t, a, r, done=t == args.T - 1)
                ret += r
        q_loss = pi_loss = log_pi = float("nan")
        if buffer.size >= args.min_buffer_size:
            for _ in range(args.grad_steps_per_epoch):
                q_loss, pi_loss, log_pi = update()
        done = epoch + 1
        if writer is not None:
            writer.writerow(
                [
                    done,
                    f"{ret.mean().item():.6g}",
                    f"{q_loss:.6g}",
                    f"{pi_loss:.6g}",
                    f"{log_alpha.exp().item():.6g}",
                    f"{log_pi:.6g}",
                    buffer.size,
                    f"{time.time() - t0:.1f}",
                ]
            )
        if done % 100 == 0:
            if log_file is not None:
                log_file.flush()
            print(
                f"[rlboed] epoch {done:6d}  return {ret.mean().item():.4f}  q_loss {q_loss:.4f}  "
                f"alpha {log_alpha.exp().item():.3g}  log_pi {log_pi:.3f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if done % args.ckpt_every == 0:
            save(done)
        if args.eval_every is not None and done % args.eval_every == 0 and done != args.n_epochs:
            run_eval(done)

    final = run_eval(args.n_epochs)
    save(args.n_epochs, eval=final)
    for f in (log_file, eval_file):
        if f is not None:
            f.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
