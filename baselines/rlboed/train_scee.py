"""RL-sCEE baseline (Blau et al. 2023, arXiv:2305.18435): RL-BOED's REDQ agent with the reward of the sequential
cross-entropy estimator instead of the sPCE. Needs only samples of the simulator: no likelihood, no gradients.

sCEE(pi, T) = E[log q(theta | h_T)] + H[p(theta)] <= EIG(pi, T) for any proposal q (their Theorem 1). q is a
conditional normalising flow trained with the agent (``baselines.rlboed.networks.PosteriorFlow``), and the reward of
experiment t is (their Eq. 7)

    r_t = log q'(theta | h_t) - log q'(theta | h_{t-1}),

which sums over an episode to log q'(theta | h_T) - log q'(theta | h_0). As in the paper (Algorithm 1, Appendix C):
- each update draws a minibatch of transitions (with the episode's theta) from the replay buffer, takes a gradient
  step on the posterior loss -mean log q(theta | h_t), then computes the minibatch's rewards (lazily, with the current
  networks) and takes RL-BOED's REDQ step on them (``baselines.rlboed.train``);
- the rewards use a target posterior q', a Polyak average of q (``posterior_tau``);
- ``fixed_initial_posterior``: log q'(theta | h_0) := 0, a constant shift of the return.
The paper gives no code; the networks follow its Appendix F.1 (RealNVP with 6 couplings and (128, 128) parameter
maps, permutation-invariant encoders with one self-attention layer of 8 heads, REDQ with N = 2).

Designs. The history holds the simulator's design rows and outcomes (not the actions), so it carries what the reading
depends on (atmospheric source: sensor position and time). The action a in (-1, 1)^action_dim gives the raw design
``action_center + action_scale * a``; simulators with ``order_design`` build the design row from it and the previous
row (atmospheric source: clipped position or move, and the time), else it is the design.

Logged: per epoch the mean of log q'(theta | h_T) + H[p(theta)] over the collected episodes; at evaluations the sCEE
with the trained q on fixed validation rollouts (theta drawn as in baselines/idad/train.py) of the stochastic and the
deterministic policy, a lower bound of their EIG, and sPCE / sNMC if the simulator has a likelihood and ``eval_L`` is
set. H[p(theta)] is that of N(0, I): every flow_bed simulator has standardised parameters. The final policy is the
result.

    .venv/bin/python -m baselines.rlboed.train_scee --config baselines/rlboed/configs/atmos_incremental_scee.yaml
"""

from __future__ import annotations

import copy
import csv
import math
import time

import torch
from torch import Tensor

from baselines.idad.train import make_sim
from baselines.rlboed.networks import PosteriorFlow, QEnsemble, TanhGaussianPolicy
from baselines.rlboed.schemas import RLSCEEConfig
from flow_bed.config import ConfigError, parse_config
from flow_bed.pipeline.policy_eval import contrastive_bounds


def action_dim(cfg: dict, sim) -> int:
    return sim.eps_dim if cfg["action_dim"] is None else cfg["action_dim"]


def build(
    cfg: dict, sim, device: torch.device
) -> tuple[TanhGaussianPolicy, QEnsemble, PosteriorFlow]:
    da, pair = action_dim(cfg, sim), sim.eps_dim + sim.y_dim
    if not hasattr(sim, "order_design") and da != sim.eps_dim:
        raise ConfigError(
            f"{type(sim).__name__} takes the raw design itself: action_dim is {sim.eps_dim}"
        )
    policy = TanhGaussianPolicy(cfg, da, sim.y_dim, pair).to(device)
    qf = QEnsemble(cfg, da, sim.y_dim, pair).to(device)
    posterior = PosteriorFlow(cfg, sim.dim, pair).to(device)
    return policy, qf, posterior


def to_design(cfg: dict, sim, a: Tensor, previous: Tensor | None) -> Tensor:
    """Actions a (B, da) in (-1, 1) -> design rows (B, de), after the rows ``previous`` (B, de; None at step 1)."""
    raw = cfg["action_center"] + cfg["action_scale"] * a
    order = getattr(sim, "order_design", None)
    if order is None:
        return raw
    return order(raw[:, None], None if previous is None else previous[:, None])[:, 0]


@torch.no_grad()
def rollout(
    cfg: dict, sim, policy: TanhGaussianPolicy, theta: Tensor, T: int, deterministic: bool
) -> Tensor:
    """T experiments on theta (B, p): the histories (B, T, de + dy) of design rows and outcomes."""
    hist = theta.new_zeros(len(theta), T, sim.eps_dim + sim.y_dim)
    eps = None
    for t in range(T):
        n = torch.full((len(theta),), t, device=theta.device)
        a, _ = policy(hist, n, deterministic=deterministic)
        eps = to_design(cfg, sim, a, eps)
        hist[:, t] = torch.cat([eps, sim.simulate(theta, eps[:, None])[:, 0]], -1)
    return hist


def prior_entropy(sim) -> float:
    """Entropy of the standard normal prior of the simulator's (standardised) parameters."""
    return 0.5 * sim.dim * math.log(2 * math.pi * math.e)


@torch.no_grad()
def evaluate(
    cfg: dict,
    sim,
    policy,
    posterior,
    *,
    T: int,
    batch: int,
    L: int | None,
    seed: int,
    device: torch.device,
    deterministic: bool,
) -> dict[str, float]:
    """On rollouts from a fixed seed (mean and standard error over rollouts): the sCEE with ``posterior``, and
    sPCE / sNMC with L contrastive samples if the simulator has a likelihood and L is given."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        theta = sim.sample_prior(batch, device)
        hist = rollout(cfg, sim, policy, theta, T, deterministic)
        terms = {"scee": posterior.log_prob(theta, hist) + prior_entropy(sim)}
        if L is not None and hasattr(sim, "log_likelihood"):
            torch.manual_seed(seed + 3)
            eps, y = hist[..., : sim.eps_dim], hist[..., sim.eps_dim :]
            terms["spce"], terms["snmc"] = contrastive_bounds(sim, theta, eps, y, L)
    out = {}
    for k, v in terms.items():
        out[k] = v.mean().item()
        out[k + "_se"] = (v.std() / math.sqrt(len(v))).item()
    return out


class ReplayBuffer:
    """FIFO buffer of transitions. A transition stores the history *after* the step (T entries, padded), the number
    n of entries before it (the state is the first n entries, the next state the first n + 1), the action, the
    episode's theta and whether the episode ended. No rewards: they are computed when a transition is used."""

    def __init__(
        self,
        capacity: int,
        T: int,
        action_dim: int,
        pair_dim: int,
        theta_dim: int,
        device: torch.device,
    ):
        self.hist = torch.zeros(capacity, T, pair_dim, device=device)
        self.n = torch.zeros(capacity, dtype=torch.long, device=device)
        self.action = torch.zeros(capacity, action_dim, device=device)
        self.theta = torch.zeros(capacity, theta_dim, device=device)
        self.done = torch.zeros(capacity, device=device)
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, hist: Tensor, n: int, action: Tensor, theta: Tensor, done: bool) -> None:
        idx = (self.ptr + torch.arange(len(hist), device=hist.device)) % self.capacity
        self.hist[idx], self.n[idx], self.action[idx] = hist, n, action
        self.theta[idx], self.done[idx] = theta, float(done)
        self.ptr = (self.ptr + len(hist)) % self.capacity
        self.size = min(self.capacity, self.size + len(hist))

    def sample(self, k: int) -> tuple[Tensor, ...]:
        idx = torch.randint(self.size, (k,), device=self.hist.device)
        return self.hist[idx], self.n[idx], self.action[idx], self.theta[idx], self.done[idx]


@torch.no_grad()
def scee_reward(posterior, theta: Tensor, hist: Tensor, n: Tensor, fixed_initial: bool) -> Tensor:
    """r = log q(theta | first n + 1 entries) - log q(theta | first n entries) (Eq. 7); with ``fixed_initial`` the
    second term is 0 for the empty history (n = 0)."""
    before = posterior.log_prob(theta, hist, n)
    if fixed_initial:
        before = before * (n > 0)
    return posterior.log_prob(theta, hist, n + 1) - before


def main(argv: list[str] | None = None) -> None:
    args = parse_config(RLSCEEConfig, argv, description=__doc__.split("\n")[0])
    if not 1 <= args.M <= args.ens_size:
        raise ConfigError("M must be between 1 and ens_size")
    if args.min_buffer_size > args.buffer_capacity or args.minibatch > args.buffer_capacity:
        raise ConfigError("min_buffer_size and minibatch must not exceed buffer_capacity")
    cfg = {
        k: (
            str(v)
            if k in ("out", "log_csv", "eval_csv", "config", "resume") and v is not None
            else v
        )
        for k, v in vars(args).items()
    }

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim = make_sim(cfg, dev)
    policy, qf, posterior = build(cfg, sim, dev)
    qf_target = copy.deepcopy(qf).requires_grad_(False)
    posterior_target = copy.deepcopy(posterior).requires_grad_(False)
    da = action_dim(cfg, sim)
    log_alpha = torch.tensor(float(args.init_log_alpha), device=dev, requires_grad=True)
    target_entropy = -float(da) if args.target_entropy is None else args.target_entropy
    pi_opt = torch.optim.Adam(policy.parameters(), lr=args.pi_lr)
    qf_opt = torch.optim.Adam(qf.parameters(), lr=args.qf_lr)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
    post_opt = torch.optim.Adam(posterior.parameters(), lr=args.posterior_lr)
    buffer = ReplayBuffer(args.buffer_capacity, args.T, da, sim.eps_dim + sim.y_dim, sim.dim, dev)
    entropy = prior_entropy(sim)
    opts = {"pi": pi_opt, "qf": qf_opt, "alpha": alpha_opt, "posterior": post_opt}

    start = 0
    if args.resume is not None:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        for name, net in (
            ("policy", policy),
            ("qf", qf),
            ("qf_target", qf_target),
            ("posterior", posterior),
            ("posterior_target", posterior_target),
        ):
            net.load_state_dict(ck[name])
        with torch.no_grad():
            log_alpha.fill_(ck["log_alpha"])
        for name, opt in opts.items():  # older checkpoints carry no optimizer states: Adam restarts
            if "optim" in ck:
                opt.load_state_dict(ck["optim"][name])
        start = ck["epoch"]
        if start >= args.n_epochs:
            raise ConfigError(
                f"n_epochs ({args.n_epochs}) must exceed the resumed checkpoint's epoch ({start})"
            )
        torch.manual_seed(args.seed + start)  # new episodes, not a replay of the first run's

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = eval_file = eval_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        new_log = args.resume is None or not args.log_csv.exists()
        log_file = open(args.log_csv, "w" if new_log else "a", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        if new_log:
            writer.writerow(
                [
                    "epoch",
                    "scee_target",
                    "post_loss",
                    "q_loss",
                    "pi_loss",
                    "alpha",
                    "log_pi",
                    "buffer",
                    "seconds",
                ]
            )
    metrics = ["scee", "scee_se"]
    if args.eval_L is not None and hasattr(sim, "log_likelihood"):
        metrics += ["spce", "spce_se", "snmc", "snmc_se"]
    eval_keys = [f"{k}_{m}" for m in ("stoch", "det") for k in metrics]
    if args.eval_csv is not None:
        args.eval_csv.parent.mkdir(parents=True, exist_ok=True)
        new_eval = args.resume is None or not args.eval_csv.exists()
        eval_file = open(args.eval_csv, "w" if new_eval else "a", newline="")  # noqa: SIM115 (closed after training)
        eval_writer = csv.writer(eval_file)
        if new_eval:
            eval_writer.writerow(["epoch", *eval_keys, "seconds"])

    def save(epoch: int, **extra) -> None:
        torch.save(
            {
                "config": cfg,
                "epoch": epoch,
                "policy": policy.state_dict(),
                "qf": qf.state_dict(),
                "qf_target": qf_target.state_dict(),
                "posterior": posterior.state_dict(),
                "posterior_target": posterior_target.state_dict(),
                "log_alpha": log_alpha.item(),
                "optim": {name: opt.state_dict() for name, opt in opts.items()},
                **extra,
            },
            args.out,
        )

    def run_eval(epoch: int) -> dict[str, float]:
        m = {}
        for mode in ("stoch", "det"):
            r = evaluate(
                cfg,
                sim,
                policy,
                posterior,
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
            f"[rl-scee] eval epoch {epoch:6d}  "
            + "  ".join(f"{k} {m[k]:.4f}" for k in eval_keys if "_se_" not in k),
            flush=True,
        )
        return m

    def update() -> tuple[float, float, float, float]:
        hist, n, a, theta, done = buffer.sample(args.minibatch)
        # posterior: maximise log q(theta | h_t) of the histories after the step (t = 1..T)
        post_loss = -posterior.log_prob(theta, hist, n + 1).mean()
        post_opt.zero_grad(set_to_none=True)
        post_loss.backward()
        post_opt.step()
        with torch.no_grad():
            for p, pt in zip(posterior.parameters(), posterior_target.parameters(), strict=True):
                pt.lerp_(p, args.posterior_tau)
        r = scee_reward(posterior_target, theta, hist, n, args.fixed_initial_posterior)

        # REDQ, as baselines/rlboed/train.py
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
        return post_loss.item(), q_loss.item() / args.ens_size, pi_loss.item(), logp.mean().item()

    t0 = time.time()
    if args.eval_every is not None:
        run_eval(start)
    for epoch in range(start, args.n_epochs):
        # collect n_parallel episodes with the stochastic policy
        theta = sim.sample_prior(args.n_parallel, dev)
        hist = torch.zeros(args.n_parallel, args.T, sim.eps_dim + sim.y_dim, device=dev)
        eps = None
        with torch.no_grad():
            for t in range(args.T):
                a, _ = policy(hist, torch.full((args.n_parallel,), t, device=dev))
                eps = to_design(cfg, sim, a, eps)
                hist[:, t] = torch.cat([eps, sim.simulate(theta, eps[:, None])[:, 0]], -1)
                buffer.add(hist.clone(), t, a, theta, done=t == args.T - 1)
            scee_target = posterior_target.log_prob(theta, hist).mean().item() + entropy
        post_loss = q_loss = pi_loss = log_pi = float("nan")
        if buffer.size >= args.min_buffer_size:
            for _ in range(args.grad_steps_per_epoch):
                post_loss, q_loss, pi_loss, log_pi = update()
        done = epoch + 1
        if writer is not None:
            writer.writerow(
                [
                    done,
                    f"{scee_target:.6g}",
                    f"{post_loss:.6g}",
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
                f"[rl-scee] epoch {done:6d}  scee_target {scee_target:.4f}  post_loss {post_loss:.4f}  "
                f"q_loss {q_loss:.4f}  alpha {log_alpha.exp().item():.3g}  log_pi {log_pi:.3f}  "
                f"({time.time() - t0:.0f}s)",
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
