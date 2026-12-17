"""Hodgkin-Huxley stage 2: history encoder + guidance (the posterior) on the frozen prior flow of train_hh_prior.py,
trained as the location-finding guidances: flow_bed's LikelihoodGuidanceModel.shared_step with the 1/b_t loss in its
expanded form (--loss-weight t_over_c_expanded) and K flow times per history, one in each of K equal slices of [0, 1)
(--flow-times K).

Data: the cells of make_hh_data.py in --data; the current range is the one of that folder and is stored in the
checkpoint. Histories: q ~ U{q_min, ..., q_max} sweeps of one cell, a random subset of its stored sweeps; q_max
ramped to Q as in train_lf_flow.py. Optimiser and one-cycle schedule: flow_bed.lf.training.train.
Logged to <out>.csv every --eval-every epochs: the mean training loss since the last row, and the unweighted squared
error on held-out cells and on the first --val-cells training cells, with fixed histories, noise and flow times (one
uniform flow time per history: the same number for every loss weight and number of flow times).
--config file.yaml sets the defaults of the arguments (runs/configs/hh/flow.yaml).

    python runs/scripts/training/train_hh_flow.py --config runs/configs/hh/flow.yaml --data checkpoints/hh_runs/r10/data \
        --prior-from checkpoints/hh_runs/prior/prior.pt --out checkpoints/hh_runs/r10/tc_b256_k32/flow.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from flow_bed.config import parse_args
from flow_bed.hh import build_hh_flow, data_range, eps_of, load_split, network_input, theta_to_z
from flow_bed.hh.builders import log_features
from flow_bed.lf.training import q_max_at, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=None, help="folder of make_hh_data.py; required")
    p.add_argument("--prior-from", type=Path, default=None, help="checkpoint of train_hh_prior.py; required")
    p.add_argument("--loss-weight", choices=["none", "t_squared", "t_over_c_expanded"], default="t_over_c_expanded")
    p.add_argument("--flow-times", type=int, default=32)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--steps-per-epoch", type=int, default=1000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--Q", type=int, default=5)
    p.add_argument("--q-min", type=int, default=1)
    p.add_argument("--guidance-hidden-dims", type=int, nargs="+", default=[512, 512, 512, 512])
    p.add_argument("--encoder", choices=["attention", "deepsets"], default="attention")
    p.add_argument("--enc-hidden-dims", type=int, nargs="+", default=[256, 256])
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--attn-layers", type=int, default=4)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--attn-ff-dim", type=int, default=256)
    p.add_argument("--n-cells", type=int, default=None, help="use only the first n training cells")
    p.add_argument("--val-cells", type=int, default=4096)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=1)
    args = parse_args(p)
    if args.data is None or args.prior_from is None:
        p.error("--data and --prior-from are required (as flags or in the config)")
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)

    prior_ck = torch.load(args.prior_from, map_location=dev)
    rng = data_range(args.data)
    cfg = {**vars(args), "out": str(args.out), "data": str(args.data), "prior_from": str(args.prior_from),
           "model": "hh", "hidden_dims": prior_ck["config"]["hidden_dims"], "current_range": rng}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    theta, I, y = load_split(args.data, "train", dev, args.n_cells)
    N, S = I.shape
    z, eps = theta_to_z(theta), eps_of(I, rng)
    flat = log_features(y).reshape(N * S, -1)
    ok = torch.isfinite(flat).all(-1)
    cfg["y_mean"], cfg["y_sd"] = flat[ok].mean(0).tolist(), flat[ok].std(0).clamp_min(1e-6).tolist()
    del flat
    print(f"train: {N} cells x {S} sweeps, currents [{rng[0]:g}, {rng[1]:g}], loss {args.loss_weight}, "
          f"{args.flow_times} flow time(s), non-finite sweeps {1 - ok.float().mean().item():.5f}", flush=True)

    prior, guidance = build_hh_flow(cfg)
    prior.to(dev).load_state_dict(prior_ck["prior"])
    prior.eval().requires_grad_(False)
    guidance.to(dev)
    total = args.epochs * args.steps_per_epoch if args.max_steps is None else args.max_steps
    warmup = int(0.002 * total)

    # held-out loss: fixed cells, histories (the first q stored sweeps, q cycling 1..Q), noise and flow times
    vth, vI, vy = load_split(args.data, "test", dev, args.val_cells)
    vz, veps, vy = theta_to_z(vth), eps_of(vI, rng), network_input(vy, cfg)
    tz, teps, ty = z[: args.val_cells], eps[: args.val_cells], network_input(y[: args.val_cells], cfg)

    @torch.no_grad()
    def eval_loss(zz, ee, yy):
        guidance.eval()
        gen = torch.Generator(device=dev).manual_seed(999)
        n, per_q = zz.shape[0], []
        for q in range(1, args.Q + 1):
            sl = slice((q - 1) * n // args.Q, q * n // args.Q)
            z1 = zz[sl]
            t = torch.rand(z1.shape[0], 1, device=dev, generator=gen).clamp(max=1 - 1e-4)
            z0 = torch.randn(z1.shape, device=dev, generator=gen)
            lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
            x = t * z1 + lam * z0
            target = z1 + lam_sp / lam * z0 - prior(x, t[:, 0])
            w = guidance(x, t[:, 0], guidance.encoder(yy[sl, :q], ee[sl, :q]))
            per_q.append(torch.nn.functional.mse_loss(w, target).item())
        guidance.train()
        return per_q

    def save(epoch):
        torch.save({"config": cfg, "prior": prior.state_dict(), "guidance": guidance.state_dict(), "epoch": epoch},
                   args.out)

    run = {"sum": 0.0, "n": 0}

    def loss_fn(step):
        q = int(torch.randint(args.q_min, q_max_at(step, args.q_min, args.Q, warmup) + 1, ()))
        idx = torch.randint(0, N, (args.batch,), device=dev)
        sw = torch.rand(args.batch, S, device=dev).argsort(1)[:, :q]
        rows = idx[:, None]
        loss = guidance.shared_step((z[idx], eps[rows, sw], network_input(y[rows, sw], cfg)))
        run["sum"] += loss.item()
        run["n"] += 1
        return loss

    log = open(args.out.with_suffix(".csv"), "w", newline="")  # noqa: SIM115
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "val_loss"] + [f"val_q{q}" for q in range(1, args.Q + 1)] +
                    ["seconds", "train_eval"])
    t0 = time.time()

    def on_epoch(epoch):
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            v, te = eval_loss(vz, veps, vy), eval_loss(tz, teps, ty)
            row = [epoch, run["sum"] / max(run["n"], 1), sum(v) / len(v)] + v + [time.time() - t0, sum(te) / len(te)]
            writer.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in row])
            log.flush()
            print(f"  epoch {epoch}: train {row[1]:.4f}  val {row[2]:.4f}  train_eval {row[-1]:.4f}", flush=True)
            run["sum"], run["n"] = 0.0, 0
        if epoch % args.ckpt_every == 0 and epoch < args.epochs:
            save(epoch)

    train("guidance", [q for q in guidance.parameters() if q.requires_grad], loss_fn, total, args.lr,
          args.steps_per_epoch, on_epoch)
    save(args.epochs if args.max_steps is None else total // args.steps_per_epoch)
    log.close()
    print(f"saved {args.out}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
