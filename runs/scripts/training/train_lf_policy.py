"""Stage 2 for location finding: train the design policy on top of the frozen flow from runs/scripts/training/train_lf_flow.py.

The policy shares the guidance model's (frozen) history encoder and only its head is trained; with --own-encoder it has
a separate, freshly initialised history encoder that is trained with the head. Settings:
400 epochs x 781 steps, Adam with a one-cycle schedule (max lr 1e-4), gradient clipping at 5, and
q ~ U{q_min, ..., q_max} adaptive steps per batch. The utilities target EIG = E[log p(theta | h)] - E[log p(theta)]:

--utility divergence  EIG = -E[div_x w(x, tau, h)] at x = tau * theta + lambda_tau * theta_0, tau ~ U[0, 1]
                      (the posterior flow contracts more than the prior flow). One tau
                      per batch and one theta_0 per sample are shared by all steps, and the policy minimises
                      sum_{t=1..q} div w(x, tau, h_{1:t}) (exact divergence by default; with Hutchinson, one
                      probe per sample, also shared by all steps).
--utility density     E[log q(theta | h_{1:q})] at the end of the rollout (Barber-Agakov lower bound on EIG), with
                      log q from the guided flow ODE (dopri5 by default, Hutchinson divergence by default, autograd).
--utility matching    the flow-matching error of the frozen guidance on the policy's histories: the policy minimises
                      E[weight_tau |r - w(x, tau, h)|^2] with r = u_tau - v_prior(x, tau), u_tau the conditional
                      velocity at x = tau * theta + lambda_tau * theta_0. With --match-weight inv_b the weight is
                      1 / b_tau = tau / c_tau, and EIG >= E[1/b_tau (|r|^2 - |r - w|^2)], whose first term does not
                      depend on the designs; the loss is that bound's negative without its first term (the same
                      gradients as 1/b_tau |r - w|^2, and finite at tau -> 1), i.e. 1/b_tau (|w|^2 - 2 r . w).
                      --match-weight none: the plain |r - w|^2; t_squared: tau^2 |r - w|^2, the weight of the
                      guidance's --loss-weight t_squared. --flow-times M: M values of tau per sample,
                      stratified over (0, 1), with their own theta_0, shared by all steps of the rollout.
                      --tau-max: stratified over (0, tau_max) instead, with the same weight (for inv_b, the part
                      of the bound below tau_max, up to the constant factor tau_max).
                      --antithetic: every sample and flow time at theta_0 and at -theta_0 (twice the guidance
                      evaluations; same expectation).
                      --policy-term as for the divergence utility. With --detach-policy-input and the attention
                      encoder, the histories of the policy's inputs are encoded without a graph and those of the
                      loss in one batched call after the rollout (the same loss and gradients, about 1.4x faster).
--policy-term final   (divergence and matching utilities) the final term div w(x, tau, h_{1:q}) alone, with q = q_max (= Q after the
                      warm-up) instead of a random q: -EIG of the whole rollout. The sum counts the information of
                      experiment s (q - s + 1) times and favours early information.
--policy-term final_random  the final term alone, like final, but with q ~ U{q_min, ..., q_max} as for sum: experiment
                      s counts once when q >= s, so the weights fall linearly instead of quadratically.
--greedy              (divergence utility, sum) each observation's token is detached once its own step's term is
                      computed, and so is the policy input: the term at step t trains only design t (its one-step
                      information gain). Without it, the term at step t also reaches every earlier
                      design through the history tokens.
--tau-max             (divergence and matching utilities) tau ~ U[0, tau_max]: the information about theta blurred by noise of std
                      (1 - tau_max) / tau_max, which caps the reward for resolving a source beyond that scale;
                      --tau-anneal-frac f raises tau_max linearly to 1 over the last f of the steps (the policy at the
                      start of the annealing is also saved as <out>_before_anneal.pt).
--tau-coarse A B      (divergence utility) per batch, tau ~ Beta(A, B) with probability alpha, else tau ~ U[0, 1] (a
                      coarse-scale curriculum, biased while alpha > 0); --tau-mix W N: alpha = 1 for the first W of the
                      steps, falls linearly to 0 over the next N, and is 0 for the rest.
--tau-density file    (divergence utility) tau ~ 0.95 rho + 0.05 U[0, 1] with rho ∝ the design-gradient RMS of
                      runs/scripts/analysis/tau_rms.py (policy designs, q ~ U{1..30}, Hutchinson; the JSON file), and
                      the loss weighted by 1 / (0.95 rho + 0.05): unbiased, with less gradient variance than U[0, 1]
                      (the uniform part bounds the weights by 20).
--config file.yaml   sets the defaults of these arguments (see runs/configs/lf and flow_bed.config).

    python runs/scripts/training/train_lf_policy.py --config runs/configs/lf/policy_div.yaml --out checkpoints/lf_policy_div.pt
    python runs/scripts/training/train_lf_policy.py --utility divergence --out checkpoints/lf_policy_div.pt
    python runs/scripts/training/train_lf_policy.py --utility density --batch 64 --out checkpoints/lf_policy_density.pt
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_bed.config import parse_args
from flow_bed.lf.builders import ENCODER_KEYS, build_encoder, build_flow, build_sim
from flow_bed.lf.tau_density import load_rho, sample_tau
from flow_bed.lf.training import q_max_at
from flow_bed.models import PosteriorSampler
from flow_bed.models.policy import Policy
from flow_bed.models.posterior_sampler import exact_divergence, hutchinson_divergence

RHO_FLOOR = 0.05  # --tau-density: weight of the uniform part of the sampling density


def prefix_pools(encoder, tokens: torch.Tensor) -> torch.Tensor:
    """encoder.pool of every prefix of ``tokens`` (B, q, e) in one call of the attention layers (padding mask):
    (q B, e + 1), ordered by prefix length 1..q and then by sample."""
    B, q, _ = tokens.shape
    idx = torch.arange(q, device=tokens.device)
    pad = (idx[None, :] > idx[:, None]).repeat_interleave(B, 0)  # (q B, q): tokens beyond the prefix
    out = encoder.attention(tokens.repeat(q, 1, 1), src_key_padding_mask=pad)
    n = (idx + 1).repeat_interleave(B)[:, None]
    pooled = (out * (~pad)[..., None]).sum(1) / n
    return torch.cat([pooled, torch.log1p(n.to(pooled.dtype))], dim=-1)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--flow-ckpt", type=Path, default=Path("checkpoints/lf_flow.pt"))
    p.add_argument("--utility", choices=["divergence", "density", "matching"], default="divergence")
    p.add_argument("--match-weight", choices=["inv_b", "none", "t_squared"], default="inv_b",
                   help="matching utility: weight 1 / b_tau = tau / c_tau of the squared error, none, or tau^2")
    p.add_argument("--flow-times", type=int, default=1,
                   help="matching utility: flow times per sample, stratified over (0, 1)")
    p.add_argument("--antithetic", action="store_true",
                   help="matching utility: every sample and flow time at theta_0 and at -theta_0")
    p.add_argument("--Q", type=int, default=30, help="number of adaptive steps (time horizon)")
    p.add_argument("--q-min", type=int, default=2)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--steps-per-epoch", type=int, default=781)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--policy-hidden-dims", type=int, nargs="+", default=[128, 128, 128, 128])
    p.add_argument("--activation", choices=["silu", "selu"], default="silu",
                   help="activation of the policy head (and of its own encoder with --own-encoder)")
    p.add_argument("--design-bound", type=float, default=None,
                   help="bound s on the designs (default: unbounded); see flow_bed.models.policy")
    p.add_argument("--bound-type", choices=["radial", "coord"], default="radial",
                   help="radial: |eps| < s; coord: each coordinate in (-s, s)")
    p.add_argument("--divergence", choices=["exact", "hutchinson"], default=None,
                   help="divergence estimator (default: exact for --utility divergence, hutchinson for density)")
    p.add_argument("--solver", default="dopri5", help="ODE solver for --utility density")
    p.add_argument("--tol", type=float, default=1e-3, help="atol = rtol of adaptive solvers for --utility density")
    p.add_argument("--n-steps", type=int, default=20, help="steps of fixed-step solvers for --utility density")
    p.add_argument("--out", type=Path, default=Path("checkpoints/lf_policy.pt"))
    p.add_argument("--log-csv", type=Path, default=None, help="write one row per training step (for convergence plots)")
    p.add_argument("--detach-policy-input", action="store_true",
                   help="detach the encoded history the policy sees: no gradient through its input")
    p.add_argument("--own-encoder", action="store_true",
                   help="give the policy its own history encoder (fresh, trained with the head) instead of the flow's")
    p.add_argument("--policy-enc-hidden-dims", type=int, nargs="+", default=None,
                   help="hidden dims of the policy's own encoder (default: as the flow's encoder)")
    p.add_argument("--policy-term", choices=["sum", "final", "final_random"], default="sum",
                   help="divergence utility: sum over the rollout's steps, or its final term only with q = q_max "
                        "(final) or with a random q (final_random)")
    p.add_argument("--greedy", action="store_true",
                   help="divergence utility, sum: detach every history token after its own step's term (and the "
                        "policy input), so each term trains only its own design")
    p.add_argument("--tau-max", type=float, default=1.0, help="divergence and matching utilities: tau ~ U[0, tau_max]")
    p.add_argument("--tau-anneal-frac", type=float, default=0.0,
                   help="raise tau_max linearly to 1 over this last fraction of the steps")
    p.add_argument("--tau-coarse", type=float, nargs=2, default=None, metavar=("A", "B"),
                   help="divergence utility: mix tau ~ Beta(A, B) into U[0, 1] with weight alpha (see --tau-mix)")
    p.add_argument("--tau-mix", type=float, nargs=2, default=[0.1, 0.8], metavar=("W", "N"),
                   help="--tau-coarse: alpha = 1 for the first W of the steps, then linearly to 0 over the next N")
    p.add_argument("--tau-density", type=Path, default=None,
                   help="divergence utility: tau from the variance-optimal density of this tau_rms.py JSON, loss "
                        "weighted by 1 / density (unbiased)")
    p.add_argument("--ckpt-every", type=int, default=10, help="also save the policy to --out every this many epochs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = parse_args(p)
    if args.divergence is None:
        args.divergence = "exact" if args.utility == "divergence" else "hutchinson"
    if args.own_encoder and args.detach_policy_input:
        p.error("--detach-policy-input would leave the policy's own encoder untrained")
    if args.greedy:
        if args.utility == "density" or args.policy_term != "sum" or args.own_encoder:
            p.error("--greedy needs --utility divergence or matching, --policy-term sum and the flow's encoder")
        args.detach_policy_input = True  # else design t reaches later terms through the policy's next input
    tau_options = [args.tau_coarse is not None, args.tau_density is not None, args.tau_max < 1 or args.tau_anneal_frac > 0]
    if sum(tau_options) > 1:
        p.error("--tau-coarse, --tau-density and --tau-max / --tau-anneal-frac are mutually exclusive")
    if args.antithetic and args.utility != "matching":
        p.error("--antithetic needs --utility matching")
    if any(tau_options[:2]) and args.utility != "divergence":
        p.error("--tau-coarse and --tau-density need --utility divergence")
    if tau_options[2] and args.utility not in ("divergence", "matching"):
        p.error("--tau-max / --tau-anneal-frac need --utility divergence or matching")
    if args.tau_coarse is not None and sum(args.tau_mix) > 1:
        p.error("--tau-mix W N needs W + N <= 1")
    cfg = {**vars(args), "flow_ckpt": str(args.flow_ckpt), "out": str(args.out), "log_csv": str(args.log_csv),
           "tau_density": str(args.tau_density)}
    if args.tau_density is not None:
        rho_taus, rho = load_rho(args.tau_density)
        cfg["tau_rho"] = {"taus": rho_taus.tolist(), "rho": rho.tolist(), "floor": RHO_FLOOR}  # as used
    if args.tau_coarse is not None:
        coarse = torch.distributions.Beta(*args.tau_coarse)

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    # frozen flow: prior, guidance and history encoder; the outcome model (sigma, m) is the flow's
    ck = torch.load(args.flow_ckpt, map_location=dev)
    sim = build_sim(ck["config"])
    cfg.update(sigma=sim.sigma, m=sim.m)
    if args.own_encoder:
        cfg["policy_encoder"] = {k: ck["config"][k] for k in ENCODER_KEYS if k in ck["config"]}
        cfg["policy_encoder"]["activation"] = args.activation
        if args.policy_enc_hidden_dims is not None:
            cfg["policy_encoder"]["enc_hidden_dims"] = args.policy_enc_hidden_dims
    prior, guidance = build_flow(ck["config"], sim)
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    guidance.to(dev).eval().requires_grad_(False)
    sampler = PosteriorSampler(
        prior, guidance, solver=args.solver, n_steps=args.n_steps, atol=args.tol, rtol=args.tol, divergence=args.divergence
    )
    nfe = [0]  # number of vector field evaluations of the density ODE, for monitoring
    sampler.cnf.register_forward_hook(lambda *_: nfe.__setitem__(0, nfe[0] + 1))

    encoder = build_encoder(cfg["policy_encoder"], sim) if args.own_encoder else guidance.encoder
    policy = Policy(encoder, sim.eps_dim, args.policy_hidden_dims, args.activation, args.design_bound,
                    args.bound_type).to(dev)
    params = list((policy if args.own_encoder else policy.net).parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, div_factor=20.0, final_div_factor=20.0, total_steps=total, pct_start=0.02
    )
    warmup = int(0.002 * total)
    anneal_start = int((1 - args.tau_anneal_frac) * total)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        writer.writerow(["step", "epoch", "q", "loss", "loss_per_q", "lr", "nfe", "seconds", "tau", "tau_weight"])

    def save(epoch: int) -> None:
        ck_out = {"config": cfg, "policy": policy.net.state_dict(), "epoch": epoch}
        if args.own_encoder:
            ck_out["encoder"] = policy.encoder.state_dict()
        torch.save(ck_out, args.out)

    t0 = time.time()
    for step in range(total):
        if args.tau_anneal_frac > 0 and step == anneal_start:
            save(step // args.steps_per_epoch)
            shutil.copy(args.out, args.out.with_name(args.out.stem + "_before_anneal.pt"))
        frac = max(0.0, (step - anneal_start) / max(total - anneal_start, 1)) if args.tau_anneal_frac > 0 else 0.0
        tau_max = args.tau_max + (1 - args.tau_max) * frac
        q_max = q_max_at(step, args.q_min, args.Q, warmup)
        q = q_max if args.policy_term == "final" else int(torch.randint(args.q_min, q_max + 1, ()))
        theta = sim.sample_prior(args.batch, dev)
        tau_weight = 1.0
        if args.utility == "divergence":
            # one tau per batch and one theta_0 per sample, shared by all steps of the rollout
            if args.tau_coarse is not None:
                w0, n = args.tau_mix
                alpha = 1.0 if step < w0 * total else max(0.0, 1 - (step / total - w0) / n) if n > 0 else 0.0
                tau0 = coarse.sample() if torch.rand(()) < alpha else torch.rand(())
            elif args.tau_density is not None:
                u = torch.rand(2)
                tau0 = u[1] if u[0] < RHO_FLOOR else torch.tensor(float(sample_tau(rho_taus, rho, u[1].numpy())))
                tau_weight = 1 / ((1 - RHO_FLOOR) * float(np.interp(float(tau0), rho_taus, rho)) + RHO_FLOOR)
            else:
                tau0 = tau_max * torch.rand(1, device=dev)  # as before the tau options
            tau = tau0.to(dev).expand(args.batch)
            lam = prior.lambda_t(tau)[:, None]
            x = (tau[:, None] * theta + lam * torch.randn_like(theta)).requires_grad_(True)
            probe = torch.randn_like(theta)  # Hutchinson probe, shared by all steps
        if args.utility == "matching":
            # M flow times per sample, stratified, each with its own theta_0; shared by all steps of the rollout
            M = args.flow_times
            n_rep = 2 * M if args.antithetic else M  # copies of the batch in the loss
            with torch.no_grad():
                tau_m = (torch.arange(M, device=dev)[:, None] + torch.rand(M, args.batch, device=dev)) / M
                tau_m = (tau_max * tau_m).clamp(max=1 - 1e-6).reshape(-1, 1)  # (M B, 1), over (0, tau_max)
                theta_m = theta.repeat(M, 1)
                theta0 = torch.randn_like(theta_m)
                if args.antithetic:  # second half: the same samples and flow times with -theta_0
                    tau_m, theta_m, theta0 = tau_m.repeat(2, 1), theta_m.repeat(2, 1), torch.cat([theta0, -theta0])
                lam, lam_sp = prior.lambda_t(tau_m), prior.lambda_sp_t(tau_m)
                x_m = tau_m * theta_m + lam * theta0
                r = theta_m + lam_sp / lam * theta0 - prior(x_m, tau_m[:, 0])  # u_tau - v_prior
                inv_b = tau_m / (lam**2 - lam_sp * tau_m)
                wt = tau_m**2 if args.match_weight == "t_squared" else torch.ones_like(tau_m)
        # phi of every observation is computed once and stored (encoder.tokens), and the stored tokens are pooled at
        # every step: tok_f for the flow's encoder, tok_o for the policy's own encoder (--own-encoder)
        enc_f, enc_o = guidance.encoder, (policy.encoder if args.own_encoder else None)
        tok_f, tok_o = [], []
        h_f = enc_f.pool(theta.new_zeros(args.batch, 0, enc_f.embed_dim))  # empty history
        h_o = enc_o.pool(theta.new_zeros(args.batch, 0, enc_o.embed_dim)) if enc_o is not None else None
        loss = 0.0
        # matching utility with a detached policy input: the policy's inputs need no graph, and the histories of the
        # loss are encoded after the rollout in one call
        batched = (args.utility == "matching" and args.detach_policy_input and not args.greedy and enc_o is None
                   and hasattr(enc_f, "attention"))
        for t in range(q):
            h_in = h_o if enc_o is not None else (h_f.detach() if args.detach_policy_input else h_f)
            xi = policy.design(h_in)[:, None]  # next design (B, 1, dx), from the history so far
            y_new = sim.simulate(theta, xi)  # reparametrised: gradients reach the design
            tok = enc_f.tokens(y_new, xi)
            if batched:
                tok_f.append(tok)
                if t < q - 1:
                    with torch.no_grad():
                        h_f = enc_f.pool(torch.cat([a.detach() for a in tok_f], dim=1))
                continue
            h_f = enc_f.pool(torch.cat(tok_f + [tok], dim=1))
            tok_f.append(tok.detach() if args.greedy else tok)  # greedy: later terms do not reach this design
            if enc_o is not None:
                tok_o.append(enc_o.tokens(y_new, xi))
                h_o = enc_o.pool(torch.cat(tok_o, dim=1))
            if args.utility == "divergence" and (args.policy_term == "sum" or t == q - 1):
                w = guidance(x, tau, h_f)
                if args.divergence == "exact":
                    div = exact_divergence(w, x, create_graph=True)
                else:
                    div = hutchinson_divergence(w, x, probe, create_graph=True)
                loss = loss + div.mean()
            if args.utility == "matching" and (args.policy_term == "sum" or t == q - 1):
                w = guidance(x_m, tau_m[:, 0], h_f.repeat(n_rep, 1))
                if args.match_weight == "inv_b":
                    loss = loss + (inv_b * (w**2 - 2 * r * w)).sum(-1).mean()  # - bound + its design-free term
                else:
                    loss = loss + (wt * (r - w) ** 2).sum(-1).mean()
        if batched:
            n_h = q if args.policy_term == "sum" else 1  # histories in the loss: every prefix, or the whole rollout
            tok_all = torch.cat(tok_f, dim=1)
            h_all = prefix_pools(enc_f, tok_all) if n_h > 1 else enc_f.pool(tok_all)  # (n_h B, out_dim)
            h_all = h_all.reshape(n_h, 1, args.batch, -1).expand(-1, n_rep, -1, -1).reshape(
                n_h * n_rep * args.batch, -1)
            w = guidance(x_m.repeat(n_h, 1), tau_m[:, 0].repeat(n_h), h_all)
            r_all = r.repeat(n_h, 1)
            if args.match_weight == "inv_b":
                err = (inv_b.repeat(n_h, 1) * (w**2 - 2 * r_all * w)).sum(-1)
            else:
                err = (wt.repeat(n_h, 1) * (r_all - w) ** 2).sum(-1)
            loss = err.reshape(n_h, -1).mean(1).sum()
        if args.utility == "density":
            nfe[0] = 0
            loss = -sampler.log_prob(theta, h_f).mean()

        opt.zero_grad()
        (tau_weight * loss).backward()  # tau_weight: 1, or 1 / rho with --tau-density
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        if writer is not None:
            nfe_step = nfe[0] if args.utility == "density" else ""
            writer.writerow([step, step // args.steps_per_epoch, q, f"{loss.item():.6g}", f"{loss.item() / q:.6g}",
                             f"{lr:.6g}", nfe_step, f"{time.time() - t0:.1f}",
                             f"{tau[0].item():.4f}" if args.utility == "divergence" else "",
                             f"{tau_weight:.4g}" if args.utility == "divergence" else ""])
        if (step + 1) % args.steps_per_epoch == 0:
            epoch = (step + 1) // args.steps_per_epoch
            if log_file is not None:
                log_file.flush()
            if epoch % args.ckpt_every == 0:
                save(epoch)
            extra = f"  nfe {nfe[0]}" if args.utility == "density" else ""
            mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
            print(f"[policy-{args.utility}] epoch {epoch:4d}  q {q:2d}  loss {loss.item():.4f}{extra}  "
                  f"peak mem {mem:.2f} GB  ({time.time() - t0:.0f}s)", flush=True)

    save(args.epochs)
    if log_file is not None:
        log_file.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
