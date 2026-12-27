"""Joint training of a J-bound policy and the flow's guidance, on the policy's own rollouts.

train_policy.py trains the policy against a frozen flow, whose guidance only saw random designs. Here both are
trained on the same rollouts, starting from a trained flow and a policy trained on it:

    policy   : maximises the J-bound of the final history h_{1:Q} at n_tau flow times (as utility: j_bound of
               train_policy.py, policy_term: final), by backpropagation through the rollout; its gradient is taken
               with respect to the policy's weights only.
    guidance : minimises its own training loss (``LikelihoodGuidanceModel.residual_loss``) on every prefix h_{1:t},
               t = 1..Q, of the same rollouts with the designs and readings detached (mean over the prefixes), plus
               ``random_mix`` x that loss on random designs of a random length (as train_flow.py), which keeps it a
               posterior off the policy's paths.

Both steps raise the same objective: J = omega_tau E[2 <w, r> - ||w||^2] is a lower bound of the EIG rate for any
guidance w, and the guidance's loss E||r - w||^2 is, up to the weight in tau and a constant, -J. So the guidance
tightens the bound on the histories the policy visits and the policy raises the tightened bound; there is no moving
reward as in RL-sCEE. The prior stays frozen. Simulators with ``order_design`` (atmospheric source) bound the designs
themselves.

Evaluation (``eval_every``): ``flow_bed.pipeline.policy_eval`` on fixed validation rollouts of Q readings with the
current guidance, so a rise mixes a tighter bound and a better policy; score the result with
runs/scripts/evaluation/benchmark_atmos.py against the initial flow and policy to tell them apart.

``no_weighting: true`` trains the policy on the unweighted flow-matching loss ||r - w||^2 instead (JADAI-style, as
in train_policy.py; not a bound); evaluation stays weighted. ``policy_term: sum_fixed`` sums the policy's loss over
every prefix h_{1:t} instead of scoring h_{1:Q} alone (JADAI's fixed-length objective).

``policy_type: static`` trains a non-adaptive policy (flow_bed.models.policy.StaticPolicy: one raw design per
experiment, shared by all rollouts) from scratch in the same way, the baseline that adaptivity has to beat.

Writes <out>_flow.pt (loadable by build_flow) and <out>_policy.pt (loadable by load_policy; static: the raw designs
under "designs"), also every ckpt_every epochs. All settings come from the YAML file given by --config (PolicyJointConfig in flow_bed.schemas).

    python runs/scripts/training/train_policy_joint.py --config runs/configs/atmos/policy_joint_incremental.yaml
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch

from flow_bed.config import ConfigError, parse_config
from flow_bed.models.policy import StaticPolicy
from flow_bed.pipeline.builders import build_flow, build_sim, load_policy
from flow_bed.pipeline.policy_eval import FLOW_TIME_METRICS, evaluate_policy
from flow_bed.pipeline.policy_loss import flow_time_point, j_bound_loss, rollout
from flow_bed.schemas import PolicyJointConfig


def main(argv: list[str] | None = None) -> None:
    args = parse_config(PolicyJointConfig, argv, description=__doc__.split("\n")[0])
    eval_keys = list(dict.fromkeys(args.eval_metrics))
    if args.eval_every is not None and (not eval_keys or set(eval_keys) - set(FLOW_TIME_METRICS)):
        raise ConfigError(f"eval_metrics must be some of {FLOW_TIME_METRICS}")
    if args.random_mix < 0:
        raise ConfigError("random_mix must not be negative")
    static = args.policy_type == "static"
    if (args.init_policy is None) != static or (args.static_init_std is None) != (not static):
        raise ConfigError("adaptive: set init_policy, static_init_std null; static: init_policy null, static_init_std")

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    ck = torch.load(args.flow_ckpt, map_location=dev, weights_only=False)
    flow_cfg = ck["config"]
    if args.Q > flow_cfg["Q"]:
        raise ConfigError(f"Q = {args.Q} exceeds the flow's Q = {flow_cfg['Q']}")
    sim = build_sim(flow_cfg)
    sim.prepare(dev)
    prior, guidance = build_flow(flow_cfg, sim)
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    prior.to(dev).eval().requires_grad_(False)
    guidance.to(dev)
    if static:
        policy = StaticPolicy(args.static_init_std * torch.randn(args.Q, sim.eps_dim)).to(dev)
        pk = {"config": {"policy_type": "static", "simulator": flow_cfg.get("simulator", "location_finding"),
                         "motion": flow_cfg.get("motion"), "Q": args.Q}}
    else:
        pk = torch.load(args.init_policy, map_location=dev, weights_only=False)
        if "encoder" not in pk:
            raise ConfigError("init_policy shares the flow's encoder; the joint training needs a policy with "
                              "own_encoder")
        policy = load_policy(pk, guidance, sim).to(dev)
    p_params = list(policy.parameters())
    g_params = [p for p in guidance.parameters() if p.requires_grad]  # encoder + guidance net (the prior is frozen)

    joint = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    flow_out = {**flow_cfg, "joint": joint}
    policy_out = {**pk["config"], "flow_ckpt": f"{args.out}_flow.pt", "joint": joint}

    total = args.epochs * args.steps_per_epoch

    def one_cycle(params, lr):
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, div_factor=20.0, final_div_factor=20.0, total_steps=total, pct_start=0.02
        )
        return opt, sched

    opt_p, sched_p = one_cycle(p_params, args.lr_policy)
    opt_g, sched_g = one_cycle(g_params, args.lr_guidance)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log_file = writer = eval_file = eval_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        writer = csv.writer(log_file)
        writer.writerow(["step", "epoch", "policy_loss", "guidance_policy", "guidance_random", "seconds"])
    if args.eval_every is not None and args.eval_csv is not None:
        args.eval_csv.parent.mkdir(parents=True, exist_ok=True)
        eval_file = open(args.eval_csv, "w", newline="")  # noqa: SIM115 (closed after training)
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["epoch", "step", *eval_keys, "seconds"])

    def save(epoch: int) -> None:
        torch.save(
            {"config": flow_out, "prior": prior.state_dict(), "guidance": guidance.state_dict(), "epoch": epoch},
            f"{args.out}_flow.pt",
        )
        weights = (
            {"designs": policy.designs.detach().clone()}
            if static
            else {"policy": policy.net.state_dict(), "encoder": policy.encoder.state_dict()}
        )
        torch.save({"config": policy_out, **weights, "epoch": epoch}, f"{args.out}_policy.pt")

    def evaluate(epoch: int) -> None:
        metrics = evaluate_policy(
            policy, guidance, prior, None, sim, eval_keys, q=args.Q, batch=args.eval_batch,
            n_tau=args.eval_n_tau, divergence=args.divergence, prior_field=args.prior_field,
            spce_contrastive=None, seed=args.seed + 1, device=dev,
        )
        if eval_writer is not None:
            eval_writer.writerow([epoch, epoch * args.steps_per_epoch, *(f"{metrics[k]:.6g}" for k in eval_keys),
                                  f"{time.time() - t0:.1f}"])
            eval_file.flush()
        print(f"[policy-joint] eval epoch {epoch:4d}  "
              + "  ".join(f"{k} {metrics[k]:.4f}" for k in eval_keys), flush=True)

    prefixes = args.policy_term == "sum_fixed"  # the policy's loss sums the terms of every prefix h_{1:t}
    enc = guidance.encoder
    t0 = time.time()
    if args.eval_every is not None:
        evaluate(0)
    for step in range(total):
        theta = sim.sample_prior(args.batch, dev)
        point = flow_time_point(prior, theta, torch.rand(args.n_tau, device=dev))
        history, eps, y = rollout(policy, enc, sim, theta, args.Q, prefixes=prefixes, return_data=True)
        policy_loss = sum(
            j_bound_loss(guidance, prior, point, h, prior_field=args.prior_field, weighted=not args.no_weighting)
            for h in (history if prefixes else [history])
        )

        # guidance: its loss on every prefix of the policy's (detached) histories, and on random designs
        tokens = enc.tokens(y.detach(), eps.detach())
        on_policy = sum(
            guidance.residual_loss(
                theta, torch.randn_like(theta), torch.rand(args.batch, device=dev), enc.pool(tokens[:, :t])
            )
            for t in range(1, args.Q + 1)
        ) / args.Q
        guidance_loss, random_loss = on_policy, None
        if args.random_mix > 0:
            q = int(torch.randint(1, args.Q + 1, ()))
            random_loss = guidance.loss(sim.training_joint(args.batch, q, dev))
            guidance_loss = (on_policy + args.random_mix * random_loss) / (1 + args.random_mix)

        # policy: gradient of the J-bound w.r.t. the policy's weights only
        grads = torch.autograd.grad(policy_loss, p_params)
        for prm, g in zip(p_params, grads, strict=True):
            prm.grad = g
        torch.nn.utils.clip_grad_norm_(p_params, max_norm=5.0)
        opt_p.step()
        sched_p.step()
        opt_g.zero_grad()
        guidance_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, max_norm=5.0)
        opt_g.step()
        sched_g.step()

        if writer is not None:
            writer.writerow([step, step // args.steps_per_epoch, f"{policy_loss.item():.6g}",
                             f"{on_policy.item():.6g}",
                             f"{random_loss.item():.6g}" if random_loss is not None else "",
                             f"{time.time() - t0:.1f}"])
        if (step + 1) % args.steps_per_epoch == 0:
            epoch = (step + 1) // args.steps_per_epoch
            if log_file is not None:
                log_file.flush()
            if epoch % args.ckpt_every == 0:
                save(epoch)
            if args.eval_every is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
                evaluate(epoch)
            print(f"[policy-joint] epoch {epoch:4d}  policy {policy_loss.item():.4f}  "
                  f"guidance {on_policy.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)

    save(args.epochs)
    for f in (log_file, eval_file):
        if f is not None:
            f.close()
    print(f"saved {args.out}_flow.pt and {args.out}_policy.pt")


if __name__ == "__main__":
    main()
