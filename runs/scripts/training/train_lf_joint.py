"""Location finding with a two-phase training schedule: pre-training on random designs, then policy and guidance jointly.

Phase 1 (pre-training, random designs): prior flow, then history encoder + guidance; pre_epochs x 781 steps each,
    one-cycle schedule (max lr 1e-3, div 1e5, final div 2, 8% warm-up).
Phase 2 (joint): joint_epochs x 781 steps, one-cycle (max lr 1e-4, div 20, final div 20, 2% warm-up) for both
    parts, gradient clipping at 5 per part. Per batch one rollout of q ~ U{q_min, ..., q_max} designs from the policy;
    the noise is shared by all steps of a rollout (flow times tau_i = (u_0 + i / B) mod 1 and theta_0
    per sample) and the policy sees the detached history state (unless no_detach_policy_input).
      policy   : minimises sum_t div w(x, tau, h_{1:t}) at x = tau theta + lambda_tau theta_0 (Hutchinson, -EIG)
      guidance : minimises sum_t of its residual loss on the policy's histories h_{1:t} (designs detached),
                 plus random_mix x q x its residual loss on a batch of q random designs (default 0)
    The prior stays frozen after phase 1. q_min defaults to 1.
init_flow skips phase 1 and starts from a trained prior + guidance (e.g. an annealed checkpoint; its architecture is
    taken from that checkpoint). design_bound bounds the policy's designs (see flow_bed.models.policy).
objective path replaces the policy's straight-path term by the prior-path integrand -div w - w . s^h at
    x = the prior-ODE trajectory through theta at time tau (s^h = s_prior + tau h, no division by c_tau), which is an
    exact per-sample estimate of log q(theta | h) - log p(theta) when averaged over tau ~ U[0, 1].
policy_term final replaces the policy's sum over t by the final term alone (h_{1:T}, -EIG of the whole rollout), with
    q = q_max (= T after the warm-up) instead of a random q: the sum counts the information of experiment s
    (q - s + 1) times and favours early information. The guidance part is unchanged (score loss on every prefix
    h_{1:t}; the random-design batch keeps a random q ~ U{q_min, ..., q_max}).
policy_term final_random keeps the final term alone but with a random q ~ U{q_min, ..., q_max} (the -EIG of a
    random-length rollout, every length weighted equally).

Writes <out>_flow.pt (prior + guidance, loadable by build_flow) and <out>_policy.pt, also every ckpt_every epochs.

All settings come from the YAML file given by --config (required, the only argument); every field of
JointConfig in flow_bed.schemas must be in it, and unknown keys are errors (see flow_bed.config).

    python runs/scripts/training/train_lf_joint.py --config runs/configs/lf/joint_div.yaml
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch import Tensor

from flow_bed.config import ConfigError, parse_config
from flow_bed.models import LikelihoodGuidanceModel, PriorFlowModel
from flow_bed.models.policy import Policy
from flow_bed.models.posterior_sampler import hutchinson_divergence
from flow_bed.pipeline.builders import GUIDANCE_LOSS, build_flow, build_guidance, resolve_sim
from flow_bed.pipeline.training import q_max_at, train
from flow_bed.schemas import JointConfig


def stratified_times(batch: int, device) -> Tensor:
    """Low-discrepancy flow times t_i = (u_0 + i / B) mod 1, shape (B,)."""
    return (torch.rand(1, device=device) + torch.arange(batch, device=device) / batch) % 1


def score_loss(guidance: LikelihoodGuidanceModel, theta1, theta0, t, history) -> Tensor:
    """The guidance's training loss (residual regression, as in shared_step) with given flow times t (B,), base noise
    theta0 and encoded history (B, out_dim)."""
    return guidance.residual_loss(theta1, theta0, t, history)


@torch.no_grad()
def prior_path(prior: PriorFlowModel, theta: Tensor, t: Tensor, steps: int) -> Tensor:
    """The prior-ODE trajectory through theta (at time 1) at per-sample times t (B,): RK4 from 1 to t."""
    h = (t - 1) / steps
    s = torch.ones_like(t)
    f = lambda x, s: prior(x, s)[0]
    x = theta
    for _ in range(steps):
        k1 = f(x, s)
        k2 = f(x + h[:, None] / 2 * k1, s + h / 2)
        k3 = f(x + h[:, None] / 2 * k2, s + h / 2)
        k4 = f(x + h[:, None] * k3, s + h)
        x = x + h[:, None] / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s = s + h
    return x


def save(cfg, prior, guidance, policy, out: str, epoch: int) -> None:
    torch.save({"config": cfg, "prior": prior.state_dict(), "guidance": guidance.state_dict(), "epoch": epoch},
               f"{out}_flow.pt")
    torch.save({"config": cfg, "policy": policy.net.state_dict(), "epoch": epoch}, f"{out}_policy.pt")


def main(argv: list[str] | None = None) -> None:
    args = parse_config(JointConfig, argv, description=__doc__.split("\n")[0])
    cfg = {**vars(args), "log_csv": str(args.log_csv), "init_flow": str(args.init_flow)}

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    ck = torch.load(args.init_flow, map_location=dev) if args.init_flow is not None else None
    try:  # the outcome model is the trained flow's
        sim = resolve_sim(ck["config"] if ck is not None else None, sigma=args.sigma, m=args.m)
    except ValueError as e:
        raise ConfigError(str(e))
    cfg.update(sigma=sim.sigma, m=sim.m, guidance_loss=GUIDANCE_LOSS)
    B, spe = args.batch, args.steps_per_epoch

    if ck is not None:
        # the architecture comes from the trained checkpoint
        model_keys = ["hidden_dims", "guidance_hidden_dims", "param", "encoder", "enc_hidden_dims", "embed_dim",
                      "attn_layers", "attn_heads", "attn_ff_dim", "activation", "y_loc", "y_scale"]
        cfg.update({k: ck["config"][k] for k in model_keys if k in ck["config"]})
        prior, guidance = build_flow(cfg, sim)
        prior.load_state_dict(ck["prior"])
        guidance.load_state_dict(ck["guidance"])
        prior.to(dev).eval()
        guidance.to(dev)
        g_params = [p for p in guidance.parameters() if p.requires_grad]
    else:
        # ---- phase 1: pre-training on random designs
        pre_total = args.pre_epochs * spe
        pre_warmup = int(0.002 * pre_total)
        prior = PriorFlowModel(sim.dim, hidden_dims=args.hidden_dims, activation=args.activation).to(dev)
        train("prior", list(prior.parameters()), lambda step: prior.shared_step(sim.sample_prior(B, dev)),
              pre_total, args.lr_pre, spe)
        prior.eval()
        guidance = build_guidance(cfg, sim, prior).to(dev)

        def pre_loss(step):
            q = int(torch.randint(args.q_min, q_max_at(step, args.q_min, args.Q, pre_warmup) + 1, ()))
            return guidance.shared_step(sim.sample_joint(B, q, dev))

        g_params = [p for p in guidance.parameters() if p.requires_grad]  # encoder + guidance net (prior is frozen)
        train("guidance-pre", g_params, pre_loss, pre_total, args.lr_pre, spe)

    # ---- phase 2: joint training
    policy = Policy(guidance.encoder, sim.eps_dim, args.policy_hidden_dims, cfg["activation"], args.design_bound,
                    args.bound_type).to(dev)
    p_params = list(policy.net.parameters())
    total = args.joint_epochs * spe
    warmup = int(0.002 * total)

    def one_cycle(params):
        opt = torch.optim.Adam(params, lr=args.lr_joint)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr_joint, div_factor=20.0, final_div_factor=20.0, total_steps=total, pct_start=0.02
        )
        return opt, sched

    opt_p, sched_p = one_cycle(p_params)
    opt_g, sched_g = one_cycle(g_params)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        writer.writerow(["step", "epoch", "q", "policy_loss", "guidance_loss", "lr", "seconds"])

    t0 = time.time()
    for step in range(total):
        q_max = q_max_at(step, args.q_min, args.Q, warmup)
        q = q_mix = int(torch.randint(args.q_min, q_max + 1, ()))  # q_mix: length of the random-design batch
        if args.policy_term == "final":
            q = q_max
        theta = sim.sample_prior(B, dev)
        # noise shared by all steps of the rollout
        tau_p = stratified_times(B, dev)
        if args.objective == "div":
            x = tau_p[:, None] * theta + prior.lambda_t(tau_p)[:, None] * torch.randn_like(theta)
        else:
            x = prior_path(prior, theta, tau_p, args.path_steps)
            with torch.no_grad():
                s_prior = prior(x, tau_p)[1]
        x = x.requires_grad_(True)
        probe = torch.randn_like(theta)
        tau_g, theta0_g = stratified_times(B, dev), torch.randn_like(theta)

        # phi of every observation is computed once and stored (encoder.tokens), and the stored tokens are pooled at
        # every step: tok_p with gradients (policy), tok_g of the detached observations (guidance score loss)
        enc = guidance.encoder
        tok_p, tok_g = [], []
        h = enc.pool(theta.new_zeros(B, 0, enc.embed_dim))  # empty history
        policy_loss = guidance_loss = 0.0
        for t in range(q):
            xi = policy.design(h if args.no_detach_policy_input else h.detach())[:, None]  # detached by default
            y_new = sim.simulate(theta, xi)
            tok_p.append(enc.tokens(y_new, xi))
            h = enc.pool(torch.cat(tok_p, dim=1))  # history incl. this step: policy loss now, policy input next step
            if args.policy_term == "sum" or t == q - 1:
                if args.objective == "div":
                    w = guidance(x, tau_p, h)
                    policy_loss = policy_loss + hutchinson_divergence(w, x, probe, create_graph=True).mean()
                else:  # -(prior-path integrand) = div w + w . (s_prior + tau h)
                    w, h_out = guidance.w_and_h(x, tau_p, h)
                    ws = (w * (s_prior + tau_p[:, None] * h_out)).sum(-1)
                    policy_loss = policy_loss + (hutchinson_divergence(w, x, probe, create_graph=True) + ws).mean()
            tok_g.append(enc.tokens(y_new.detach(), xi.detach()))
            guidance_loss = guidance_loss + score_loss(guidance, theta, theta0_g, tau_g, enc.pool(torch.cat(tok_g, 1)))
        if args.random_mix > 0:  # keep the guidance accurate off the policy's histories
            guidance_loss = guidance_loss + args.random_mix * q * guidance.shared_step(sim.sample_joint(B, q_mix, dev))

        # policy: gradient of the divergence utility w.r.t. the policy weights only
        grads = torch.autograd.grad(policy_loss, p_params)
        for prm, g in zip(p_params, grads):
            prm.grad = g
        torch.nn.utils.clip_grad_norm_(p_params, max_norm=5.0)
        lr = opt_p.param_groups[0]["lr"]
        opt_p.step()
        sched_p.step()
        # guidance + encoder: score loss on the policy's (detached) histories
        opt_g.zero_grad()
        guidance_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, max_norm=5.0)
        opt_g.step()
        sched_g.step()

        if writer is not None:
            writer.writerow([step, step // spe, q, f"{policy_loss.item():.6g}", f"{guidance_loss.item():.6g}",
                             f"{lr:.6g}", f"{time.time() - t0:.1f}"])
        if (step + 1) % spe == 0:
            epoch = (step + 1) // spe
            if log_file is not None:
                log_file.flush()
            print(f"[joint] epoch {epoch:4d}  q {q:2d}  policy {policy_loss.item():.4f}  "
                  f"guidance {guidance_loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
            if epoch % args.ckpt_every == 0:
                save(cfg, prior, guidance, policy, args.out, epoch)

    save(cfg, prior, guidance, policy, args.out, args.joint_epochs)
    if log_file is not None:
        log_file.close()
    print(f"saved {args.out}_flow.pt and {args.out}_policy.pt")


if __name__ == "__main__":
    main()
