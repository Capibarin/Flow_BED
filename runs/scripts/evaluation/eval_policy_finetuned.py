"""Evaluate fixed design policies by the J-bound of a posterior fine-tuned on their own rollouts.

A policy trained against a flow is scored by that flow's J-bound, so a flow that is poor on the policy's histories
biases the comparison of policies. Here each policy stays fixed and the posterior is adapted to it:

1. posterior: a pre-trained flow (init_flow: train_flow.py checkpoint, which also fixes the simulator), or a new
   one with the simulator and architecture of a train_flow.py config (flow_config; its prior is trained first for
   prior_steps). Optionally pre-trained (pretrain_steps > 0) on random histories of q ~ U{pretrain_q_min, ..., Q}
   designs, as in train_flow.py. This is done once and shared by all policies.
2. per policy: a copy of that posterior is fine-tuned (guidance and its history encoder; the prior stays frozen) for
   finetune_steps on the policy's rollouts of Q experiments, a share random_fraction of each batch on random designs
   instead (against forgetting). Loss: the guidance's flow-matching loss (LikelihoodGuidanceModel.loss).
3. the J-bound (and the other eval_metrics) of the fine-tuned posterior on the policy's rollouts of Q experiments
   (flow_bed.pipeline.policy_eval.evaluate_policy), mean +- standard error over eval_repeats independent validation
   sets. The flow-time metrics are also reported before fine-tuning (stage "start") and, with eval_every, during it.

The policy's designs never depend on the fine-tuned flow: a policy with its own encoder (own_encoder) keeps it; one
that shares its flow's encoder gets a frozen copy of the encoder of the flow it was trained with (its config's
flow_ckpt), while the fine-tuned posterior has its own. A checkpoint of baselines/rlboed/train_scee.py (RL-sCEE) is
also accepted: its policy runs deterministically (the mean action) on its own history of design rows and outcomes,
exactly as in that script, for the policy's own number of experiments T (= Q). So is one of baselines/idad/train.py
(iDAD) whose design network reads the simulator's designs (net_input: design), as in that script. A non-adaptive
policy of train_policy_joint.py (policy_type: static) runs its fixed designs; the entry "random" in policies is
random designs, distributed as the simulator's own random histories (flow_bed.models.policy.RandomPolicy). The validation seeds are the same for every policy and stage
(common theta and noise). Location-finding-type simulators only (not the inverse PDE).

Writes <out_dir>/eval.csv (policy x stage x metric) and <out_dir>/results.json (final estimates per policy); with
save_flows also <out_dir>/flow_pretrained.pt and <out_dir>/flow_<i>_<policy stem>.pt (train_flow.py format).

All settings come from the YAML file given by --config (PolicyEvalConfig in flow_bed.schemas).

    python runs/scripts/evaluation/eval_policy_finetuned.py --config runs/configs/pk/eval_policy_finetuned.yaml
"""

from __future__ import annotations

import copy
import csv
import json
import math
import time

import torch
from torch import Tensor, nn

from flow_bed.config import ConfigError, load_config, parse_config
from flow_bed.models import PriorFlowModel
from flow_bed.models.flow_matching import LEGACY_ACTIVATION
from flow_bed.models.policy import Policy, RandomPolicy, StaticPolicy
from flow_bed.pipeline.builders import (
    GUIDANCE_LOSS,
    OUTCOME_KEYS,
    build_encoder,
    build_flow,
    build_guidance,
    build_sim,
)
from flow_bed.pipeline.policy_eval import FLOW_TIME_METRICS, evaluate_policy
from flow_bed.pipeline.policy_loss import rollout
from flow_bed.pipeline.training import estimate_y_normalization, train
from flow_bed.schemas import FlowSettings, PolicyEvalConfig

EVAL_SEED = 10_000  # validation sets use seeds seed + EVAL_SEED + 10 r (evaluate_policy uses seed .. seed + 3)


def check_args(args: PolicyEvalConfig) -> None:
    if (args.init_flow is None) == (args.flow_config is None):
        raise ConfigError("set exactly one of init_flow and flow_config")
    if (args.flow_config is None) != (args.prior_steps is None):
        raise ConfigError("prior_steps is set exactly when flow_config is")
    if not args.policies:
        raise ConfigError("policies must name at least one checkpoint")
    if not 1 <= args.pretrain_q_min <= args.Q:
        raise ConfigError("pretrain_q_min and Q must satisfy 1 <= pretrain_q_min <= Q")
    if min(args.pretrain_steps, args.finetune_steps, args.prior_steps or 0) < 0:
        raise ConfigError("the step counts must not be negative")
    if args.flow_config is not None and args.prior_steps < 1:
        raise ConfigError("a new flow needs prior_steps >= 1")
    if min(args.batch, args.log_every, args.eval_batch, args.eval_repeats, args.eval_n_tau) < 1:
        raise ConfigError("batch, log_every, eval_batch, eval_repeats and eval_n_tau must be positive")
    if not 0 <= args.random_fraction < 1:
        raise ConfigError("random_fraction must be in [0, 1)")
    if args.eval_every is not None and (args.eval_every < 1 or args.eval_every % args.log_every):
        raise ConfigError("eval_every must be a positive multiple of log_every")
    if "j_bound" not in args.eval_metrics:
        raise ConfigError("eval_metrics must contain j_bound")
    if any(m in args.eval_metrics for m in ("spce", "snmc")) != (args.eval_spce_L is not None):
        raise ConfigError("eval_spce_L is set exactly when eval_metrics contains spce or snmc")


def load(path, dev) -> dict:
    return torch.load(path, map_location=dev, weights_only=False)


def reject_latent(cfg: dict) -> None:
    if cfg.get("simulator") == "inverse_pde" or cfg.get("latent_dim") is not None:
        raise ConfigError("inverse PDE (latent) flows: use runs/scripts/pde/train_pde_posterior.py")


def pretrained_flow(args: PolicyEvalConfig, dev):
    """(flow config, simulator, prior, guidance) of init_flow."""
    ck = load(args.init_flow, dev)
    cfg = dict(ck["config"])
    reject_latent(cfg)
    sim = build_sim(cfg)
    sim.prepare(dev)
    prior, guidance = build_flow(cfg, sim)
    prior.load_state_dict(ck["prior"])
    guidance.load_state_dict(ck["guidance"])
    return cfg, sim, prior.to(dev), guidance.to(dev)


def new_flow(args: PolicyEvalConfig, dev):
    """(flow config, simulator, prior, guidance) of a new flow from flow_config; the prior is trained here."""
    fa = load_config(args.flow_config, FlowSettings)
    cfg = {**fa.model_dump(mode="json"), "init_prior": None, "init_flow": None}
    reject_latent(cfg)
    sim = build_sim(cfg)
    sim.prepare(dev)
    cfg.update(theta_dim=int(sim.dim), eps_dim=int(sim.eps_dim), y_dim=int(sim.y_dim), guidance_loss=GUIDANCE_LOSS,
               flow_dim=int(sim.dim))
    if fa.normalize_y:
        cfg["y_loc"], cfg["y_scale"] = estimate_y_normalization(sim, fa.normalization_samples, fa.batch, fa.Q, dev)
    prior = PriorFlowModel(sim.dim, hidden_dims=fa.hidden_dims, activation=fa.activation).to(dev)
    train("prior", list(prior.parameters()), lambda step: prior.loss(sim.sample_prior(fa.batch, dev)),
          args.prior_steps, fa.lr, args.log_every)
    prior.eval()
    return cfg, sim, prior, build_guidance(cfg, sim, prior).to(dev)


def check_simulator(path, pcfg: dict, flow_cfg: dict, sim, note: bool = True) -> None:
    """The policy was trained on the same simulator (and outcome model; MINFLUX: beam pattern) as the posterior's.
    ``note``: print what differs but is allowed (MINFLUX: the counts model)."""
    name = flow_cfg.get("simulator", "location_finding")
    if pcfg.get("simulator", "location_finding") != name:
        raise ConfigError(f"{path}: policy simulator {pcfg.get('simulator')!r} differs from the flow's {name!r}")
    for k in OUTCOME_KEYS:
        if k in pcfg and hasattr(sim, k) and pcfg[k] != getattr(sim, k):
            raise ConfigError(f"{path}: policy {k} = {pcfg[k]} differs from the flow's {getattr(sim, k)}")
    pattern, counts = getattr(sim, "pattern", None), getattr(sim, "counts", None)  # minflux
    if "pattern" in pcfg and pcfg["pattern"] != pattern:  # a different experiment
        raise ConfigError(f"{path}: policy pattern {pcfg['pattern']!r} differs from the flow's {pattern!r}")
    if note and "counts" in pcfg and pcfg["counts"] != counts:  # e.g. scored on the exact counts
        print(f"note: {path} was trained with counts {pcfg['counts']!r} and is scored with {counts!r}")


class SCEEHistory(nn.Module):
    """The history an RL-sCEE policy reads, as a flow_bed encoder for ``rollout``: a token is the row (design,
    outcome) of one experiment, and the pooled history is the rows so far, zero-padded to T, with their number."""

    def __init__(self, sim, T: int):
        super().__init__()
        self.T = T
        self.embed_dim = sim.eps_dim + sim.y_dim

    def tokens(self, y: Tensor, eps: Tensor) -> Tensor:
        return torch.cat([eps, y], -1)

    def pool(self, tokens: Tensor) -> tuple[Tensor, int]:
        n = tokens.shape[1]
        return torch.cat([tokens, tokens.new_zeros(len(tokens), self.T - n, self.embed_dim)], 1), n


class SCEEPolicy(nn.Module):
    """A deterministic RL-sCEE policy with flow_bed's ``Policy`` interface (``encoder``, ``design``): the action
    a = tanh(mean) becomes the raw design action_center + action_scale a, which ``rollout`` passes to the simulator's
    order_design, as baselines/rlboed/train_scee.py does."""

    def __init__(self, cfg: dict, net: nn.Module, sim):
        super().__init__()
        self.net = net
        self.encoder = SCEEHistory(sim, cfg["T"])
        self.center, self.scale = cfg["action_center"], cfg["action_scale"]

    def design(self, history: tuple[Tensor, int]) -> Tensor:
        hist, n = history
        a, _ = self.net(hist, torch.full((len(hist),), n, device=hist.device), deterministic=True)
        return self.center + self.scale * a


def scee_policy(path, pk: dict, flow_cfg: dict, sim, dev, Q: int) -> tuple[SCEEPolicy, dict]:
    pcfg = pk["config"]
    check_baseline_simulator(path, pcfg, flow_cfg)
    if pcfg["T"] != Q:
        raise ConfigError(f"{path}: the RL-sCEE policy runs T = {pcfg['T']} experiments, not Q = {Q}")
    # imported here: flow_bed policies need no baselines package (on the path when run as a module from the root)
    from baselines.rlboed.train_scee import build as build_scee

    net = build_scee(pcfg, sim, dev)[0]
    net.load_state_dict(pk["policy"])
    return SCEEPolicy(pcfg, net, sim).to(dev).eval().requires_grad_(False), {**pcfg, "Q": pcfg["T"]}


class IDADHistory(SCEEHistory):
    """The history an iDAD design network reads, as a flow_bed encoder: the (design, outcome) rows so far."""

    def pool(self, tokens: Tensor) -> Tensor:
        return tokens


class IDADPolicy(nn.Module):
    """An iDAD design network with flow_bed's ``Policy`` interface: the next design is to_design(u) of its output u
    on the history so far, which ``rollout`` passes to the simulator's order_design, as baselines/idad/rollout.py."""

    def __init__(self, net: nn.Module, sim):
        super().__init__()
        self.net = net
        self.sim = sim
        self.encoder = IDADHistory(sim, 0)

    def design(self, history: Tensor) -> Tensor:
        from baselines.idad.rollout import to_design

        de = self.sim.eps_dim
        return to_design(self.sim, self.net(history[..., :de], history[..., de:]))


def check_baseline_simulator(path, pcfg: dict, flow_cfg: dict) -> None:
    if pcfg["simulator"] != flow_cfg.get("simulator", "location_finding"):
        raise ConfigError(f"{path}: policy simulator {pcfg['simulator']!r} differs from the flow's")
    for k, v in pcfg["sim_settings"].items():
        if k in flow_cfg and flow_cfg[k] != v:
            raise ConfigError(f"{path}: policy {k} = {v!r} differs from the flow's {flow_cfg[k]!r}")


def idad_policy(path, pk: dict, flow_cfg: dict, sim, dev, Q: int) -> tuple[IDADPolicy, dict]:
    pcfg = pk["config"]
    check_baseline_simulator(path, pcfg, flow_cfg)
    if pcfg.get("net_input", "u") != "design":
        raise ConfigError(f"{path}: the iDAD design network reads its raw outputs u (net_input), not the designs")
    if pcfg["T"] != Q:
        raise ConfigError(f"{path}: the iDAD policy runs T = {pcfg['T']} experiments, not Q = {Q}")
    from baselines.idad.networks import build_design_net

    net = build_design_net(pcfg, sim.eps_dim, sim.y_dim)
    net.load_state_dict(pk["design"])
    return IDADPolicy(net, sim).to(dev).eval().requires_grad_(False), {**pcfg, "Q": pcfg["T"]}


def fixed_policy(path, flow_cfg: dict, sim, dev, Q: int) -> tuple[Policy | SCEEPolicy | IDADPolicy, dict]:
    """The frozen policy of ``path`` on an encoder that the fine-tuning does not touch: its own, or a copy of the
    encoder of the flow it was trained with (an RL-sCEE policy: its own history, ``scee_policy``)."""
    if str(path) == "random":
        return RandomPolicy(sim).to(dev).eval(), {"policy_type": "random", "Q": Q}
    pk = load(path, dev)
    if "designs" in pk:  # non-adaptive (train_policy_joint.py, policy_type: static)
        pcfg = pk["config"]
        if pcfg["simulator"] != flow_cfg.get("simulator", "location_finding") or pcfg["motion"] != flow_cfg.get(
            "motion"
        ):
            raise ConfigError(f"{path}: the static designs were trained on another simulator than the flow's")
        if len(pk["designs"]) != Q:
            raise ConfigError(f"{path}: {len(pk['designs'])} static designs, not Q = {Q}")
        return StaticPolicy(pk["designs"]).to(dev).eval().requires_grad_(False), pcfg
    if "posterior" in pk and "qf" in pk:
        return scee_policy(path, pk, flow_cfg, sim, dev, Q)
    if "design" in pk and "critic" in pk:
        return idad_policy(path, pk, flow_cfg, sim, dev, Q)
    pcfg = pk["config"]
    check_simulator(path, pcfg, flow_cfg, sim, note=False)  # main has checked every policy, with the notes
    if "encoder" in pk:
        encoder = build_encoder(pcfg["policy_encoder"], sim)
        encoder.load_state_dict(pk["encoder"])
    else:
        source = load(pcfg["flow_ckpt"], dev)
        encoder = build_encoder(source["config"], sim)
        encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in source["guidance"].items()
                                 if k.startswith("encoder.")})
    policy = Policy(encoder, sim.eps_dim, pcfg["policy_hidden_dims"], pcfg.get("activation", LEGACY_ACTIVATION),
                    pcfg.get("design_bound"), pcfg.get("bound_type", "radial"))
    policy.net.load_state_dict(pk["policy"])
    return policy.to(dev).eval().requires_grad_(False), pcfg


def main(argv: list[str] | None = None) -> None:
    args = parse_config(PolicyEvalConfig, argv, description=__doc__.split("\n")[0])
    check_args(args)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    flow_cfg, sim, prior, guidance = (pretrained_flow if args.init_flow is not None else new_flow)(args, dev)
    prior.eval().requires_grad_(False)
    flow_metrics = [m for m in args.eval_metrics if m in FLOW_TIME_METRICS]
    free_metrics = [m for m in args.eval_metrics if m not in FLOW_TIME_METRICS]  # spce, snmc, true_eig
    if any(m in free_metrics for m in ("spce", "snmc")) and not hasattr(sim, "log_likelihood"):
        raise ConfigError(f"spce and snmc need a likelihood, which {type(sim).__name__} does not have")
    if "true_eig" in free_metrics and not hasattr(sim, "analytic_eig"):
        raise ConfigError(f"true_eig needs an analytic EIG, which {type(sim).__name__} does not have")
    for path in args.policies:  # before the pre-training: every policy was trained on the flow's simulator
        if str(path) == "random":
            continue
        pk = load(path, "cpu")
        # flow_bed policies only: static designs and the baselines are checked in fixed_policy
        if not ("designs" in pk or {"posterior", "qf"} <= pk.keys() or {"design", "critic"} <= pk.keys()):
            check_simulator(path, pk["config"], flow_cfg, sim)
    if args.Q > flow_cfg["Q"]:
        print(f"note: Q = {args.Q} exceeds the flow's Q = {flow_cfg['Q']} (longest history it was trained on)")

    def save_flow(model, path, **extra) -> None:
        torch.save({"config": flow_cfg, "prior": prior.state_dict(), "guidance": model.state_dict(), **extra}, path)

    def guidance_params(model):
        return [p for p in model.parameters() if p.requires_grad]

    # 1) optional pre-training on random histories (shared by all policies)
    if args.pretrain_steps > 0:
        guidance.train()

        def pretrain_loss(step):
            q = int(torch.randint(args.pretrain_q_min, args.Q + 1, ()))
            return guidance.loss(sim.training_joint(args.batch, q, dev))

        train("pretrain", guidance_params(guidance), pretrain_loss, args.pretrain_steps, args.pretrain_lr,
              args.log_every)
        if args.save_flows:
            save_flow(guidance, args.out_dir / "flow_pretrained.pt", pretrain_steps=args.pretrain_steps)

    def evaluate(policy, model, metrics) -> dict[str, tuple[float, float]]:
        """Mean and standard error over eval_repeats validation sets of each metric."""
        model.eval()
        runs = [
            evaluate_policy(policy, model, prior, None, sim, metrics, q=args.Q, batch=args.eval_batch,
                            n_tau=args.eval_n_tau, divergence="exact", prior_field=args.prior_field,
                            spce_contrastive=args.eval_spce_L, seed=args.seed + EVAL_SEED + 10 * r, device=dev)
            for r in range(args.eval_repeats)
        ]
        model.train()
        out = {}
        for m in metrics:
            vals = torch.tensor([run[m] for run in runs], dtype=torch.float64)
            se = vals.std().item() / math.sqrt(len(vals)) if len(vals) > 1 else float("nan")
            out[m] = (vals.mean().item(), se)
        return out

    csv_rows, results = [], {}

    def record(name: str, stage: str, step: int, metrics: dict[str, tuple[float, float]]) -> None:
        csv_rows.extend((name, stage, step, m, mean, se) for m, (mean, se) in metrics.items())
        print(f"[{name}] {stage:>6} step {step:6d}  "
              + "  ".join(f"{m} {mean:.4f} ± {se:.4f}" for m, (mean, se) in metrics.items())
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    # 2) + 3) per policy: fine-tune a copy of the posterior on its rollouts, then evaluate
    n_random = round(args.batch * args.random_fraction)
    for i, path in enumerate(args.policies):
        name = f"{i}_{path.stem}"
        policy, pcfg = fixed_policy(path, flow_cfg, sim, dev, args.Q)
        model = copy.deepcopy(guidance)  # the shared (pre-trained) posterior itself is never changed
        torch.manual_seed(args.seed + 1)  # the same fine-tuning random stream for every policy
        record(name, "start", 0, evaluate(policy, model, flow_metrics))

        def finetune_loss(step, policy=policy, model=model):
            theta = sim.sample_prior(args.batch - n_random, dev)
            with torch.no_grad():  # the policy reads its own (frozen) encoder: designs independent of the posterior
                _, eps, y = rollout(policy, policy.encoder, sim, theta, args.Q, return_data=True)
            if n_random:
                theta_r, eps_r, y_r = sim.training_joint(n_random, args.Q, dev)
                theta, eps, y = torch.cat([theta, theta_r]), torch.cat([eps, eps_r]), torch.cat([y, y_r])
            return model.loss((theta, eps, y))

        def on_log(epoch, policy=policy, model=model, name=name):
            step = epoch * args.log_every
            if args.eval_every is not None and step % args.eval_every == 0 and step < args.finetune_steps:
                record(name, "train", step, evaluate(policy, model, flow_metrics))

        if args.finetune_steps > 0:
            model.train()
            train(f"finetune {name}", guidance_params(model), finetune_loss, args.finetune_steps, args.finetune_lr,
                  args.log_every, on_log)
        final = evaluate(policy, model, flow_metrics + free_metrics)
        record(name, "final", args.finetune_steps, final)
        results[name] = {
            "policy": str(path),
            "policy_Q": pcfg.get("Q"),
            "metrics": {m: {"mean": mean, "se": se} for m, (mean, se) in final.items()},
        }
        if args.save_flows:
            save_flow(model, args.out_dir / f"flow_{name}.pt", policy=str(path), finetune_steps=args.finetune_steps)

    with open(args.out_dir / "eval.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "stage", "step", "metric", "mean", "se"])
        writer.writerows(csv_rows)
    summary = {"config": args.model_dump(mode="json"), "flow": str(args.init_flow or args.flow_config),
               "results": results}
    (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print("\nfinal J-bound (nats, mean ± SE over validation sets):")
    for name, res in results.items():
        jb = res["metrics"]["j_bound"]
        print(f"  {name:40s} {jb['mean']:.4f} ± {jb['se']:.4f}")
    print(f"wrote {args.out_dir}/eval.csv, results.json")


if __name__ == "__main__":
    main()
