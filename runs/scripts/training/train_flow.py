"""Train prior and posterior flows: location finding (default), inverse PDE, iDAD pharmacokinetic or SIR model.

PDE YAML configs can select a learned field autoencoder with ``latent_dim``
and cached dense GPU propagation with ``solver_backend: dense``. The frozen
autoencoder and its latent normalization are saved with both flow checkpoints.

Pre-training on random designs (K = 2 sources in 2D, theta ~ N(0, I), random designs eps ~ N(0, I)):
50 epochs x 781 steps (200k samples / batch 256), Adam with a one-cycle schedule (max lr 1e-3), gradient clipping
at 5, and the number of observations per batch q ~ U{q_min, ..., q_max}, with q_max ramped from q_min to Q.
prior_epochs trains the prior for a different number of epochs than the guidance; normalize_y standardises the
observations in the history encoder with their mean and std in histories of Q random designs (stored in the config).

The script is the same for every simulator; what differs comes from the simulator (flow_bed.simulators.base):
sim.prepare(device) does its one-off set-up (PDE operators, the SIR path bank) and sim.training_joint(n, q, device)
gives the training histories (independent random designs; for the inverse PDE, prefixes of random sensor
trajectories; for MINFLUX, partly histories whose designs follow the earlier observations, as a tracking policy's
do). A field representation (the PDE autoencoder) is trained first only if latent_dim is set.
init_prior skips the prior's training and uses the (frozen) prior of a checkpoint of this script instead (or of any
checkpoint with "config" and "prior", e.g. a prior-only one); its architecture comes from that checkpoint, and the
random seed is reset before the guidance is built, so the guidance does not depend on how the prior was obtained.
prior_only trains the prior alone and saves it (config + prior) to out, for a later init_prior.
sigma and m set the outcome model y ~ N(log(b + sum_k a / (m + |xi - theta_k|^2)), sigma^2) (stored in the config;
the policy scripts take it from the flow's checkpoint, see build_sim).
ckpt_every n also saves the model to out every n epochs of the guidance's training. save_epochs [e1, e2, ...] keeps a
separate copy at each listed guidance epoch, <out stem>_ep{e:04d}.pt (e.g. to study the flow at stages of training;
the prior is the same in all of them).
The policy is trained afterwards with runs/scripts/training/train_policy.py or runs/scripts/training/train_lf_joint.py.

All settings come from the YAML file given by --config (required, the only argument); every field of
the flow settings models in flow_bed.schemas must be in it, and unknown keys are errors (see flow_bed.config).

    python runs/scripts/training/train_flow.py --config runs/configs/lf/flow_attn.yaml
"""

from __future__ import annotations

import torch

from flow_bed.config import ConfigError, parse_config
from flow_bed.models import PriorFlowModel
from flow_bed.models.flow_matching import LEGACY_ACTIVATION
from flow_bed.pipeline.builders import (
    GUIDANCE_LOSS,
    build_autoencoder,
    build_guidance,
    build_sim,
    validate_prior_config,
)
from flow_bed.pipeline.latent import train_autoencoder
from flow_bed.pipeline.training import (
    estimate_y_normalization,
    q_max_at,
    train,
)
from flow_bed.schemas import FlowSettings


def main(argv: list[str] | None = None) -> None:
    args = parse_config(
        FlowSettings, argv, description=__doc__.split("\n")[0]
    )
    if not 1 <= args.q_min <= args.Q:
        raise ConfigError("q_min and Q must satisfy 1 <= q_min <= Q")
    if min(args.batch, args.steps_per_epoch, args.epochs) < 1:
        raise ConfigError("batch, steps_per_epoch and epochs must be positive")
    if args.prior_epochs is not None and args.prior_epochs < 1:
        raise ConfigError("prior_epochs must be positive")
    if args.normalize_y and args.normalization_samples < 2:
        raise ConfigError("normalization_samples must be at least 2")
    if args.save_epochs is not None and (
        len(set(args.save_epochs)) != len(args.save_epochs) or not all(1 <= e <= args.epochs for e in args.save_epochs)
    ):
        raise ConfigError("save_epochs must be distinct epochs between 1 and epochs")
    if args.prior_only and args.init_prior is not None:
        raise ConfigError("prior_only trains a prior; it cannot start from init_prior")
    cfg = {
        **vars(args),
        "out": str(args.out),
        "init_prior": str(args.init_prior) if args.init_prior is not None else None,
    }

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim_dev = torch.device(args.sim_device)
    sim = build_sim(cfg)
    cfg.update(theta_dim=int(sim.dim), eps_dim=int(sim.eps_dim), y_dim=int(sim.y_dim), guidance_loss=GUIDANCE_LOSS)
    cfg["flow_dim"] = int(cfg.get("latent_dim") or sim.dim)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sim.prepare(sim_dev)
    ck = None
    init_flow = args.init_flow
    initial_checkpoint = init_flow or args.init_prior
    if initial_checkpoint is not None:
        ck = torch.load(initial_checkpoint, map_location=dev)
        try:
            validate_prior_config(cfg, ck["config"])
        except ValueError as exc:
            raise ConfigError(str(exc))
        if ck["config"].get("activation", LEGACY_ACTIVATION) != args.activation:
            raise ConfigError(f"activation {args.activation} differs from the prior's ({ck['config'].get('activation')})")
    autoencoder = build_autoencoder(cfg, sim)
    representation = {}
    if autoencoder is not None:
        autoencoder = autoencoder.to(dev)
        ae_path = args.out.with_suffix(".autoencoder.pt")
        ae_checkpoint = cfg.get("autoencoder", {}).get("checkpoint")
        if ck is not None or ae_checkpoint is not None:
            ae_saved = ck if ck is not None else torch.load(ae_checkpoint, map_location=dev)
            autoencoder.load_state_dict(ae_saved["autoencoder"])
            ae_metrics = ae_saved.get("autoencoder_validation", ae_saved.get("validation", {}))
        else:
            ae_metrics = train_autoencoder(autoencoder, sim, cfg, dev, ae_path)
        autoencoder.eval().requires_grad_(False)
        representation = {"autoencoder": autoencoder.state_dict(), "autoencoder_validation": ae_metrics}

    @torch.no_grad()
    def encode(fields):
        fields = fields.to(dev)
        return autoencoder.encode(fields) if autoencoder is not None else fields

    if init_flow is not None:
        cfg.update({key: ck["config"][key] for key in ("y_loc", "y_scale") if key in ck["config"]})
    elif args.normalize_y and not args.prior_only:
        cfg["y_loc"], cfg["y_scale"] = estimate_y_normalization(sim, args.normalization_samples, args.batch, args.Q, sim_dev)
        print(f"y standardisation: loc {cfg['y_loc']:.3f}  scale {cfg['y_scale']:.3f}", flush=True)
    total = args.epochs * args.steps_per_epoch
    warmup = int(0.002 * total)

    if ck is not None:
        cfg["hidden_dims"] = ck["config"]["hidden_dims"]
        prior = PriorFlowModel(cfg["flow_dim"], hidden_dims=cfg["hidden_dims"], activation=args.activation).to(dev)
        prior.load_state_dict(ck["prior"])
        torch.manual_seed(args.seed)
    else:
        # 1) prior flow on fresh prior samples
        prior = PriorFlowModel(cfg["flow_dim"], hidden_dims=args.hidden_dims, activation=args.activation).to(dev)
        prior_total = (args.prior_epochs or args.epochs) * args.steps_per_epoch
        train(
            "prior",
            list(prior.parameters()),
            lambda step: prior.loss(encode(sim.sample_prior(args.batch, sim_dev))),
            prior_total,
            args.lr,
            args.steps_per_epoch,
        )
        prior_checkpoint = {"config": cfg, "prior": prior.state_dict(), **representation}
        torch.save(prior_checkpoint, args.out if args.prior_only else args.out.with_suffix(".prior.pt"))
        if args.prior_only:
            print(f"saved {args.out}")
            return
    prior.eval()

    # 2) encoder + guidance on histories of q random designs (the prior is frozen inside the guidance model)
    guidance = build_guidance(cfg, sim, prior).to(dev)
    if init_flow is not None:
        guidance.load_state_dict(ck["guidance"])
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch, path=None):
        torch.save(
            {
                "config": cfg,
                "prior": prior.state_dict(),
                "guidance": guidance.state_dict(),
                "epoch": epoch,
                **representation,
            },
            args.out if path is None else path,
        )

    def guidance_loss(step):
        q = int(torch.randint(args.q_min, q_max_at(step, args.q_min, args.Q, warmup) + 1, ()))
        theta, eps, y = sim.training_joint(args.batch, q, sim_dev)
        return guidance.loss((encode(theta), eps.to(dev), y.to(dev)))

    def on_epoch(epoch):
        if args.ckpt_every and epoch % args.ckpt_every == 0 and epoch < args.epochs:
            save(epoch)
        if args.save_epochs is not None and epoch in args.save_epochs:
            save(epoch, args.out.with_name(f"{args.out.stem}_ep{epoch:04d}.pt"))

    train(
        "guidance",
        [p for p in guidance.parameters() if p.requires_grad],
        guidance_loss,
        total,
        args.lr,
        args.steps_per_epoch,
        on_epoch,
    )
    save(args.epochs)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
