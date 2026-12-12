"""Stage 1 for location finding: train the prior flow, then the history encoder + likelihood guidance on random designs.

Pre-training on random designs (K = 2 sources in 2D, theta ~ N(0, I), random designs eps ~ N(0, I)):
50 epochs x 781 steps (200k samples / batch 256), Adam with a one-cycle schedule (max lr 1e-3), gradient clipping
at 5, and the number of observations per batch q ~ U{q_min, ..., q_max}, with q_max ramped from q_min to Q.
--prior-epochs trains the prior for a different number of epochs than the guidance; --normalize-y standardises the
observations in the history encoder with their mean and std under random designs (stored in the config).
--init-prior skips the prior's training and uses the (frozen) prior of a checkpoint of this script instead (or of any
checkpoint with "config" and "prior", e.g. a prior-only one); its architecture comes from that checkpoint, and the
random seed is reset before the guidance is built, so the guidance does not depend on how the prior was obtained.
--prior-only trains the prior alone and saves it (config + prior) to --out, for a later --init-prior.
--sigma and --m set the outcome model y ~ N(log(b + sum_k a / (m + |xi - theta_k|^2)), sigma^2) (stored in the config;
the policy scripts take it from the flow's checkpoint, see build_sim).
--fixed-q trains the guidance on histories of exactly Q observations (no random q and no ramp), for a posterior that
is only needed at the full horizon; shorter histories are then outside its training.
--loss-weight weights the guidance's squared error at flow time t with t^2 (t_squared) or t / c_t (t_over_c), see
LikelihoodGuidanceModel; --weight-cap limits the weight from above. t_over_c_expanded is the t / c_t loss written
out for the network output h (w = c_t h) without its network-independent term (guidance with --param h only).
--flow-times K evaluates the guidance's loss at K flow times per history, one in each of K equal slices of [0, 1)
(default 1: one uniform flow time per history; guidance only). --antithetic evaluates each of them at the noise
sample theta_0 and at -theta_0 (guidance only).
--direct-posterior trains instead a posterior flow without a prior (PosteriorFlowModel: the history encoder and one
network for the posterior velocity, with the guidance's architecture and schedule) and saves config + "posterior";
--posterior-param sets its output parametrisation, --loss-weight and --weight-cap apply to it as well.
--ckpt-every n also saves the model to --out every n epochs of the guidance's training.
--config file.yaml sets the defaults of these arguments (see runs/configs/lf and flow_bed.config).
The policy is trained afterwards with runs/scripts/training/train_lf_policy.py or runs/scripts/training/train_lf_joint.py.

    python runs/scripts/training/train_lf_flow.py --config runs/configs/lf/flow_attn.yaml --out checkpoints/lf_flow_attn.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flow_bed.config import parse_args
from flow_bed.lf.builders import build_guidance, build_posterior, build_sim
from flow_bed.lf.training import q_max_at, train
from flow_bed.models import PriorFlowModel
from flow_bed.models.flow_matching import LEGACY_ACTIVATION


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--Q", type=int, default=30, help="maximum number of observations (time horizon)")
    p.add_argument("--q-min", type=int, default=2)
    p.add_argument("--fixed-q", action="store_true",
                   help="every batch has exactly Q observations instead of q ~ U{q_min, ..., q_max}")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--prior-epochs", type=int, default=None, help="epochs for the prior (default: --epochs)")
    p.add_argument("--normalize-y", action="store_true", help="standardise y in the history encoder")
    p.add_argument("--param", choices=["w", "h"], default="w", help="guidance output parametrisation")
    p.add_argument("--loss-weight", choices=["none", "t_squared", "t_over_c", "t_over_c_expanded"], default="none",
                   help="weight of the guidance's squared error at flow time t: 1, t^2 or t / c_t; t_over_c_expanded: "
                        "t |r - h|^2 - t (1 - c_t) |h|^2 for w = c_t h (guidance only)")
    p.add_argument("--weight-cap", type=float, default=None, help="upper limit of that weight (default: none)")
    p.add_argument("--flow-times", type=int, default=1,
                   help="flow times per history in the guidance's loss: 1 - one uniform t; K > 1 - K stratified ones")
    p.add_argument("--antithetic", action="store_true",
                   help="guidance's loss at theta_0 and -theta_0 for every history and flow time")
    p.add_argument("--steps-per-epoch", type=int, default=781, help="200k samples / batch 256")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--guidance-hidden-dims", type=int, nargs="+", default=None,
                   help="hidden layers of the guidance network (default: --hidden-dims)")
    p.add_argument("--encoder", choices=["deepsets", "attention"], default="deepsets")
    p.add_argument("--enc-hidden-dims", type=int, nargs="+", default=[128, 128])
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--attn-layers", type=int, default=4)
    p.add_argument("--attn-heads", type=int, default=2)
    p.add_argument("--attn-ff-dim", type=int, default=None,
                   help="feed-forward width of the attention layers (default: 2 x --embed-dim)")
    p.add_argument("--activation", choices=["silu", "selu"], default="silu", help="activation of all MLPs")
    p.add_argument("--sigma", type=float, default=0.5, help="observation noise std of y")
    p.add_argument("--m", type=float, default=1e-4, help="offset m in a / (m + |xi - theta_k|^2)")
    p.add_argument("--init-prior", type=Path, default=None,
                   help="use the frozen prior of this checkpoint instead of training one (see above)")
    p.add_argument("--prior-only", action="store_true", help="train and save the prior alone (see above)")
    p.add_argument("--direct-posterior", action="store_true",
                   help="train the posterior velocity directly, without a prior flow (see above)")
    p.add_argument("--posterior-param", choices=["v", "c"], default="v",
                   help="output of the direct posterior: v, or theta_t + c_t * net (c)")
    p.add_argument("--out", type=Path, default=Path("checkpoints/lf_flow.pt"))
    p.add_argument("--ckpt-every", type=int, default=None,
                   help="also save the model to --out every this many epochs of the guidance's training")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    args = parse_args(p)
    if args.prior_only and args.init_prior is not None:
        p.error("--prior-only trains a prior; it cannot start from --init-prior")
    if args.direct_posterior and (args.prior_only or args.init_prior is not None):
        p.error("--direct-posterior has no prior: it cannot be combined with --prior-only or --init-prior")
    if args.direct_posterior and (args.flow_times != 1 or args.antithetic):
        p.error("--flow-times and --antithetic apply to the guidance only")
    cfg = {**vars(args), "out": str(args.out), "init_prior": str(args.init_prior)}

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim = build_sim(cfg)
    if args.normalize_y:
        _, _, y = sim.sample_joint(1_000_000, 1, dev)  # observations under random designs
        cfg["y_loc"], cfg["y_scale"] = y.mean().item(), y.std().item()
        print(f"y standardisation: loc {cfg['y_loc']:.3f}  scale {cfg['y_scale']:.3f}", flush=True)
    total = args.epochs * args.steps_per_epoch
    warmup = int(0.002 * total)

    def sample_q(step):
        if args.fixed_q:
            return args.Q
        return int(torch.randint(args.q_min, q_max_at(step, args.q_min, args.Q, warmup) + 1, ()))

    if args.direct_posterior:
        posterior = build_posterior(cfg, sim).to(dev)
        args.out.parent.mkdir(parents=True, exist_ok=True)

        def save_posterior(epoch):
            torch.save({"config": cfg, "posterior": posterior.state_dict(), "epoch": epoch}, args.out)

        def posterior_loss(step):
            return posterior.shared_step(sim.sample_joint(args.batch, sample_q(step), dev))

        def on_posterior_epoch(epoch):
            if args.ckpt_every and epoch % args.ckpt_every == 0 and epoch < args.epochs:
                save_posterior(epoch)

        train("posterior", list(posterior.parameters()), posterior_loss, total, args.lr, args.steps_per_epoch,
              on_posterior_epoch)
        save_posterior(args.epochs)
        print(f"saved {args.out}")
        return

    if args.init_prior is not None:
        ck = torch.load(args.init_prior, map_location=dev)
        if ck["config"].get("activation", LEGACY_ACTIVATION) != args.activation:
            p.error(f"--activation {args.activation} differs from the prior's ({ck['config'].get('activation')})")
        cfg["hidden_dims"] = ck["config"]["hidden_dims"]
        prior = PriorFlowModel(sim.dim, hidden_dims=cfg["hidden_dims"], activation=args.activation).to(dev)
        prior.load_state_dict(ck["prior"])
        torch.manual_seed(args.seed)
    else:
        # 1) prior flow on fresh prior samples
        prior = PriorFlowModel(sim.dim, hidden_dims=args.hidden_dims, activation=args.activation).to(dev)
        prior_total = (args.prior_epochs or args.epochs) * args.steps_per_epoch
        train("prior", list(prior.parameters()), lambda step: prior.shared_step(sim.sample_prior(args.batch, dev)),
              prior_total, args.lr, args.steps_per_epoch)
        if args.prior_only:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "prior": prior.state_dict()}, args.out)
            print(f"saved {args.out}")
            return
    prior.eval()

    # 2) encoder + guidance on histories of q random designs (the prior is frozen inside the guidance model)
    guidance = build_guidance(cfg, sim, prior).to(dev)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch):
        torch.save({"config": cfg, "prior": prior.state_dict(), "guidance": guidance.state_dict(), "epoch": epoch},
                   args.out)

    def guidance_loss(step):
        return guidance.shared_step(sim.sample_joint(args.batch, sample_q(step), dev))

    def on_epoch(epoch):
        if args.ckpt_every and epoch % args.ckpt_every == 0 and epoch < args.epochs:
            save(epoch)

    train("guidance", [p for p in guidance.parameters() if p.requires_grad], guidance_loss,
          total, args.lr, args.steps_per_epoch, on_epoch)
    save(args.epochs)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
