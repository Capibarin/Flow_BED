"""Stage 2: train the design policy on top of the frozen flow from runs/scripts/training/train_flow.py.

Simulators: location finding, the iDAD pharmacokinetic and SIR models, atmospheric source inversion, iterative
MINFLUX and the linear-Gaussian toy; the simulator and its settings come from the flow checkpoint (build_sim), so the
same config keys serve all of them. The inverse PDE has its own script (runs/scripts/pde/train_pde_policy.py: latent
flows, sensor-movement actions) and is rejected here.
What differs between simulators is handled by the simulator: sim.prepare(device) (the SIR path bank),
sim.order_design in the rollout (SIR: increasing measurement times; atmospheric source: sensor moves, bounded there,
so design_bound null; MINFLUX: the pattern re-centred on the previous one and resized, bounded there, so
design_bound null is required, see sim.bounds_designs) and sim.design_box, the range designs must stay in
(PK and SIR: (-1, 1), mapped to times), which the policy's design_bound (bound_type coord) must respect. The policy's Q
may not exceed the flow's Q (longer histories than the flow was trained on). A simulator without a gradient in the
designs (sim.design_gradient false: MINFLUX with counts multinomial) is rejected.

The policy shares the guidance model's (frozen) history encoder and only its head is trained; with own_encoder it has
a separate, freshly initialised history encoder that is trained with the head. Settings:
400 epochs x 781 steps, Adam with a one-cycle schedule (max lr 1e-4), gradient clipping at 5, and rollouts of Q
adaptive experiments. All utilities target EIG = E[log p(theta | h)] - E[log p(theta)]:

utility divergence  EIG = -E[div_x w(x, tau, h)] at x = tau * theta + lambda_tau * theta_0, tau ~ U[0, 1]
                      (the posterior flow contracts more than the prior flow), on the final history h_{1:q}: the
                      policy minimises div w(x, tau, h_{1:q}) averaged over n_tau flow times per batch with one
                      theta_0 per sample and tau (exact divergence, or Hutchinson with one probe per sample and tau).
                      The rollout is shared by all n_tau flow times.
utility density     E[log q(theta | h_{1:q})] at the end of the rollout (Barber-Agakov lower bound on EIG), with
                      log q from the guided flow ODE (dopri5 by default, Hutchinson divergence by default, autograd).
utility j_loss      omega_tau E||w||^2 at the same points as divergence (omega_tau = tau / c_tau): the plug-in
                      estimate of the EIG rate, whose integral over tau is the EIG; not a bound.
utility spce        -sPCE with spce_L contrastive prior samples and the simulator's true likelihood (iDAD-style, no flow
                      involved; only for simulators with a likelihood): a reference for what the policy class can reach.
utility j_bound     J = omega_tau E[2 <w, r> - ||w||^2] with r = u_tau - v_prior(x), a lower bound on the EIG rate
                      (equal at w = w*); no divergence. See flow_bed.pipeline.policy_loss.
prior_field         (j_bound) the prior score in r: "learned" (the frozen prior network) or "gaussian" (analytic,
                      s = -x / (tau^2 + lambda_tau^2), exact for theta ~ N(0, I); J is then a certified bound).
no_weighting        (j_bound; optional, default false) train on the unweighted FM loss ||r - w||^2 instead, i.e. -J
                      without omega_tau (JADAI-style): no EIG bound, and on PK its policies reach ~0.07 nats less EIG
                      and get stuck more often. Evaluation and checkpoint selection still use the weighted J.
policy_term         (optional, default final) which histories the loss scores; q_max is ramped from q_min to Q over
                      the first 0.2% of the steps.
                      final: the final history h_{1:q} with q = q_max: -EIG of the whole rollout, the policy's
                      objective for a fixed number of experiments.
                      sum (flow-time utilities): the sum of the terms of every prefix h_{1:t}, t = 1..q, of a rollout
                      of q ~ U{q_min, ..., q_max}, all at the same flow-time points: experiment s counts (q - s + 1)
                      times, which favours early information. (JADAI's default: random length r ~ U{1, ..., R(n)}.)
                      sum_fixed (flow-time utilities): the same sum over every prefix, but of a rollout of q = q_max
                      (= Q after the warm-up): experiment s counts (Q - s + 1) times. (JADAI's fixed-length variant,
                      better at the final horizon in their Appendix B.)
                      final_random: the final term alone, but with q ~ U{q_min, ..., q_max}: experiment s counts once
                      when q >= s, so the weights fall linearly instead of quadratically.
                      Evaluation always scores full rollouts of Q, so the settings are compared on the same metric.
greedy              (optional, default false; policy_term sum or sum_fixed, detach_policy_input,
                      detach_previous_design) each observation's token is detached once its own step's history is
                      formed: the term at step t trains only design t (its one-step information gain). Without it,
                      the term at step t also reaches every earlier design through the history.
detach_policy_input the policy's input carries no gradient to the earlier designs: the loss reaches each design through
                      its own observation, not through the policy's later decisions (no nested backpropagation
                      through time, as in JADAI). The flow's history the policy reads is detached; with own_encoder,
                      the policy's encoder reads detached designs and observations and is still trained through the
                      designs it proposes.
detach_previous_design (optional, default true; with detach_policy_input) also detach the previous design that
                      order_design builds on (SIR: increasing times; atmospheric source, incremental motion:
                      r_t = r_{t-1} + step_t; MINFLUX: the previous centre and size). false keeps that chain
                      differentiable, so a design is credited for how
                      it shifts the later designs, and only the policy's input is cut (JADAI's cut exactly).
tau_sampling        (divergence and J utilities) how the n_tau flow times are drawn: "shared" - n_tau independent
                      draws, each used for the whole batch; "stratified" - every rollout gets its own flow time in
                      each of the n_tau equal slices of [0, tau_max) (same expectation, lower variance; not with
                      tau_coarse).
tau_max             (divergence and J utilities) tau ~ U[0, tau_max]: the information about theta blurred by noise of std
                      (1 - tau_max) / tau_max, which caps the reward for resolving theta beyond that scale;
                      tau_anneal_frac f raises tau_max linearly to 1 over the last f of the steps (the policy at the
                      start of the annealing is also saved as <out>_before_anneal.pt).
tau_coarse A B      (divergence and J utilities) per batch, tau ~ Beta(A, B) with probability alpha, else tau ~ U[0, 1] (a
                      coarse-scale curriculum, biased while alpha > 0); tau_mix W N: alpha = 1 for the first W of the
                      steps, falls linearly to 0 over the next N, and is 0 for the rest.

eval_every n        every n epochs (and before training) the policy is evaluated on fixed validation rollouts of length
                      Q with the eval_metrics (flow_bed.pipeline.policy_eval: eig_div, eig_j, j_bound, ba, true_eig, spce and snmc
                      with eval_spce_L contrastive samples where the simulator has a likelihood); rows go to eval_csv, and
                      the policy with the best value of its utility's metric (or, if that is not evaluated, of the
                      first metric) is saved as <out>_best.pt.

All settings come from the YAML file given by --config (required, the only argument); every field of
PolicyConfig in flow_bed.schemas must be in it, and unknown keys are errors (see flow_bed.config).

    python runs/scripts/training/train_policy.py --config runs/configs/lf/policy_div.yaml
"""

from __future__ import annotations

import csv
import shutil
import time

import torch

from flow_bed.config import ConfigError, parse_config
from flow_bed.models import PosteriorSampler
from flow_bed.models.policy import Policy
from flow_bed.pipeline.builders import (
    ENCODER_KEYS,
    MINFLUX_KEYS,
    OUTCOME_KEYS,
    build_encoder,
    build_flow,
    build_sim,
)
from flow_bed.pipeline.policy_eval import SELECT, evaluate_policy
from flow_bed.pipeline.policy_loss import (
    density_loss,
    divergence_loss,
    flow_time_point,
    j_bound_loss,
    j_loss,
    rollout,
    spce_loss,
    stratified_taus,
)
from flow_bed.pipeline.training import q_max_at
from flow_bed.schemas import PolicyConfig


def sum_terms(terms: list[torch.Tensor]) -> torch.Tensor:
    """The loss of one history as it is; of several (policy_term: sum or sum_fixed, one per prefix h_{1:t}) their
    sum."""
    return terms[0] if len(terms) == 1 else torch.stack(terms).sum()


def main(argv: list[str] | None = None) -> None:
    args = parse_config(PolicyConfig, argv, description=__doc__.split("\n")[0])
    tau_options = [args.tau_coarse is not None, args.tau_max < 1 or args.tau_anneal_frac > 0]
    if sum(tau_options) > 1:
        raise ConfigError("tau_coarse and tau_max / tau_anneal_frac are mutually exclusive")
    flow_time = args.utility not in ("density", "spce")  # the utility is evaluated at flow times tau
    if (args.utility == "spce") != (args.spce_L is not None):
        raise ConfigError("spce_L is set exactly when utility is spce")
    if any(tau_options) and not flow_time:
        raise ConfigError("the tau options need a flow-time utility (divergence, j_loss, j_bound)")
    if args.n_tau < 1 or (args.n_tau > 1 and not flow_time):
        raise ConfigError("n_tau must be at least 1, and more than 1 needs a flow-time utility")
    if args.prior_field == "gaussian" and args.utility != "j_bound":
        raise ConfigError("prior_field: gaussian is only used by utility: j_bound")
    if args.no_weighting and args.utility != "j_bound":
        raise ConfigError("no_weighting is only used by utility: j_bound")
    prefixes = args.policy_term in ("sum", "sum_fixed")  # the loss scores every prefix h_{1:t}
    if prefixes and not flow_time:
        raise ConfigError(f"policy_term: {args.policy_term} needs a flow-time utility (divergence, j_loss, j_bound)")
    if not args.detach_previous_design and not args.detach_policy_input:
        raise ConfigError("detach_previous_design: false is only used with detach_policy_input: true")
    if args.greedy and (not prefixes or not args.detach_policy_input or not args.detach_previous_design):
        raise ConfigError("greedy needs policy_term: sum or sum_fixed, detach_policy_input: true and "
                          "detach_previous_design: true "
                          "(else design t reaches the later terms through the policy's next input or the next design)")
    if args.eval_every is not None and min(args.eval_every, args.eval_batch, args.eval_n_tau) < 1:
        raise ConfigError("eval_every, eval_batch and eval_n_tau must be positive")
    if args.tau_sampling == "stratified" and args.tau_coarse is not None:
        raise ConfigError("tau_sampling: stratified draws uniform flow times; it cannot be used with tau_coarse")
    if args.tau_coarse is not None and sum(args.tau_mix) > 1:
        raise ConfigError("tau_mix [W, N] needs W + N <= 1")
    cfg = {**vars(args), "flow_ckpt": str(args.flow_ckpt), "out": str(args.out), "log_csv": str(args.log_csv),
           "eval_csv": str(args.eval_csv)}
    if args.tau_coarse is not None:
        coarse = torch.distributions.Beta(*args.tau_coarse)

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    # frozen flow: prior, guidance and history encoder; the simulator and its settings are the flow's
    ck = torch.load(args.flow_ckpt, map_location=dev)
    flow_cfg = ck["config"]
    simulator = flow_cfg.get("simulator", "location_finding")
    if simulator == "inverse_pde" or flow_cfg.get("latent_dim") is not None:
        raise ConfigError("inverse PDE (latent) flows: use runs/scripts/pde/train_pde_policy.py")
    if args.Q > flow_cfg["Q"]:
        raise ConfigError(f"Q = {args.Q} exceeds the flow's Q = {flow_cfg['Q']} (longest history it was trained on)")
    sim = build_sim(flow_cfg)
    if sim.design_box is not None and (
        args.design_bound is None or args.bound_type != "coord" or args.design_bound > sim.design_box
    ):
        raise ConfigError(f"{simulator} designs must lie in (-{sim.design_box}, {sim.design_box}) per coordinate: "
                          f"set bound_type: coord and design_bound <= {sim.design_box}")
    if not sim.design_gradient:
        raise ConfigError(f"the flow's {simulator} simulator has no gradient in the designs, so no policy can be "
                          "trained on it (minflux: train the flow with counts: gaussian)")
    if sim.bounds_designs and args.design_bound is not None:
        raise ConfigError(f"{simulator} bounds its designs in order_design: set design_bound: null")
    sim.prepare(dev)
    if args.utility == "spce" and not hasattr(sim, "log_likelihood"):
        raise ConfigError(f"utility spce needs a likelihood, which {type(sim).__name__} does not have")
    cfg["simulator"] = simulator
    cfg.update({k: getattr(sim, k) for k in OUTCOME_KEYS if hasattr(sim, k)})  # location finding: sigma, m
    cfg.update({k: getattr(sim, k) for k in MINFLUX_KEYS if hasattr(sim, k)})  # minflux: pattern, counts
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
        writer.writerow(["step", "epoch", "q", "loss", "loss_per_q", "lr", "nfe", "seconds", "tau"])

    def save(epoch: int, path=None, **extra) -> None:
        ck_out = {"config": cfg, "policy": policy.net.state_dict(), "epoch": epoch, **extra}
        if args.own_encoder:
            ck_out["encoder"] = policy.encoder.state_dict()
        torch.save(ck_out, args.out if path is None else path)

    eval_keys = list(dict.fromkeys(args.eval_metrics))  # in the given order, without repeats
    if args.eval_every is not None and not eval_keys:
        raise ConfigError("eval_metrics must name at least one metric when eval_every is set")
    contrastive = [m for m in ("spce", "snmc") if m in eval_keys]
    if contrastive and not hasattr(sim, "log_likelihood"):
        raise ConfigError(f"eval_metrics: {contrastive} need a likelihood, which {type(sim).__name__} does not have")
    if "true_eig" in eval_keys and not hasattr(sim, "analytic_eig"):
        raise ConfigError(f"eval_metrics: true_eig needs an analytic EIG, which {type(sim).__name__} does not have")
    if bool(contrastive) != (args.eval_spce_L is not None):
        raise ConfigError("eval_spce_L is set exactly when eval_metrics contains spce or snmc")
    select = SELECT[args.utility] if SELECT[args.utility] in eval_keys else (eval_keys or [None])[0]
    eval_file = eval_writer = None
    if args.eval_every is not None and args.eval_csv is not None:
        args.eval_csv.parent.mkdir(parents=True, exist_ok=True)
        eval_file = open(args.eval_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["epoch", "step", *eval_keys, "seconds"])
    best = [-float("inf")]
    best_path = args.out.with_name(args.out.stem + "_best.pt")

    def evaluate(epoch: int) -> None:
        """Validation metrics of the current policy; keeps <out>_best.pt."""
        metrics = evaluate_policy(
            policy, guidance, prior, sampler, sim, eval_keys, q=args.Q, batch=args.eval_batch,
            n_tau=args.eval_n_tau, divergence=args.divergence, prior_field=args.prior_field,
            spce_contrastive=args.eval_spce_L, seed=args.seed + 1, device=dev,
        )
        if eval_writer is not None:
            eval_writer.writerow([epoch, epoch * args.steps_per_epoch, *(f"{metrics[k]:.6g}" for k in eval_keys),
                                  f"{time.time() - t0:.1f}"])
            eval_file.flush()
        print(f"[policy-{args.utility}] eval epoch {epoch:4d}  "
              + "  ".join(f"{k} {metrics[k]:.4f}" for k in eval_keys), flush=True)
        if metrics[select] > best[0]:
            best[0] = metrics[select]
            save(epoch, best_path, eval=metrics)

    def draw_tau(step: int, tau_max: float) -> torch.Tensor:
        """One flow time of the divergence / J utilities for this step (drawn n_tau times)."""
        if args.tau_coarse is not None:  # Beta(A, B) with probability alpha, else U[0, 1]
            w0, n = args.tau_mix
            alpha = 1.0 if step < w0 * total else max(0.0, 1 - (step / total - w0) / n) if n > 0 else 0.0
            return coarse.sample() if torch.rand(()) < alpha else torch.rand(())
        return tau_max * torch.rand(1, device=dev)  # U[0, tau_max]

    t0 = time.time()
    if args.eval_every is not None:
        evaluate(0)
    for step in range(total):
        if args.tau_anneal_frac > 0 and step == anneal_start:
            save(step // args.steps_per_epoch)
            shutil.copy(args.out, args.out.with_name(args.out.stem + "_before_anneal.pt"))
        frac = max(0.0, (step - anneal_start) / max(total - anneal_start, 1)) if args.tau_anneal_frac > 0 else 0.0
        tau_max = args.tau_max + (1 - args.tau_max) * frac
        q_max = q_max_at(step, args.q_min, args.Q, warmup)
        fixed = args.policy_term in ("final", "sum_fixed")
        q = q_max if fixed else int(torch.randint(args.q_min, q_max + 1, ()))  # rollout length
        theta = sim.sample_prior(args.batch, dev)
        if flow_time:
            if args.tau_sampling == "stratified":
                taus = stratified_taus(args.n_tau, args.batch, tau_max, dev)  # (n_tau, B)
            else:
                taus = torch.cat([draw_tau(step, tau_max).reshape(1).to(dev) for _ in range(args.n_tau)])
            point = flow_time_point(prior, theta, taus)  # drawn before the rollout

        # Rollout
        if args.utility == "spce":
            history, eps, y = rollout(policy, guidance.encoder, sim, theta, q,
                                      detach_policy_input=args.detach_policy_input,
                                      detach_previous_design=args.detach_previous_design, return_data=True)
        else:
            history = rollout(policy, guidance.encoder, sim, theta, q, detach_policy_input=args.detach_policy_input,
                              detach_previous_design=args.detach_previous_design, greedy=args.greedy,
                              prefixes=prefixes)

        hs = list(history) if prefixes else [history]  # every prefix h_{1:t}, or the final one

        # Loss computation
        if args.utility == "divergence":
            loss = sum_terms([divergence_loss(guidance, point, h, divergence=args.divergence) for h in hs])
        elif args.utility == "j_loss":
            loss = sum_terms([j_loss(guidance, prior, point, h) for h in hs])
        elif args.utility == "j_bound":
            loss = sum_terms([j_bound_loss(guidance, prior, point, h, prior_field=args.prior_field,
                                           weighted=not args.no_weighting) for h in hs])
        elif args.utility == "spce":
            loss = spce_loss(sim, theta, eps, y, args.spce_L)
        else:
            nfe[0] = 0
            loss = density_loss(sampler, theta, history)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        if writer is not None:
            nfe_step = nfe[0] if args.utility == "density" else ""
            writer.writerow(
                [
                    step,
                    step // args.steps_per_epoch,
                    q,
                    f"{loss.item():.6g}",
                    f"{loss.item() / q:.6g}",
                    f"{lr:.6g}",
                    nfe_step,
                    f"{time.time() - t0:.1f}",
                    ";".join(f"{t:.4f}" for t in point.taus(args.batch).tolist()) if flow_time else "",
                ]
            )
        if (step + 1) % args.steps_per_epoch == 0:
            epoch = (step + 1) // args.steps_per_epoch
            if log_file is not None:
                log_file.flush()
            if epoch % args.ckpt_every == 0:
                save(epoch)
            if args.eval_every is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
                evaluate(epoch)
            extra = f"  nfe {nfe[0]}" if args.utility == "density" else ""
            mem = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0.0
            print(f"[policy-{args.utility}] epoch {epoch:4d}  q {q:2d}  loss {loss.item():.4f}{extra}  "
                  f"peak mem {mem:.2f} GB  ({time.time() - t0:.0f}s)", flush=True)

    save(args.epochs)
    if log_file is not None:
        log_file.close()
    if eval_file is not None:
        eval_file.close()
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
