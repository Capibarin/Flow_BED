"""Hodgkin-Huxley stage 3: design policies on the frozen flow of train_hh_flow.py, with the matching utility of
train_lf_policy.py and train_sir_policy.py and the design gradient by finite differences in the current.

Policy: I_s = lo + (hi - lo) sigmoid(net(encoded history of sweeps 1..s-1)), [lo, hi] the current range of the flow;
only net is trained (frozen flow and encoder). A rollout has --sweeps sweeps.
Utility of a history h after n sweeps, for the true parameters z of the cell: the matching loss
  L_n = E_t[weight_t |r - w(x_t, t, h)|^2],   r = u_t - v_prior(x_t, t),
with --flow-times flow times per cell, one in each equal slice of (0, 1), each with its own noise sample, and
--match-weight inv_b (weight 1 / b_t = t / c_t; the loss is then written as 1 / b_t (|w|^2 - 2 r . w), the negative
of our bound), t_squared or none.
Design gradient: the simulator is not differentiated. Every sweep s is simulated at I_s, I_s + h and I_s - h
(--fd-step h in uA/cm^2, kept inside the range) with the same noise; the sweeps after a shifted sweep are chosen
again by the policy from the shifted history and simulated again with the noise they had, and
  slope_s,n = (L_n(history from sweep s at I_s + h) - L_n(... at I_s - h)) / (I+ - I-)
is the total derivative of L_n in I_s. The policy is updated with the surrogate sum over (s, n) of
stopgrad(slope_s,n) I_s, the gradient of L_n with the history attached to the later sweeps:
  --policy-term final   n = --sweeps only: the final term on the full history
  --policy-term sum     every n >= s: the sum over the history lengths
A step simulates sweeps x (sweeps + 2) sweeps per cell.
--detach-history leaves the later sweeps as they were (the policy input is detached: the slope leaves out that
the later sweeps would have been chosen differently); a step then simulates 3 x sweeps sweeps per cell.
Several weights (--match-weight inv_b t_squared none) train one policy each in the same process, on the same cells,
noise and flow times, with one simulator call per sweep for all of them (the simulator is the cost of a step); --out
must then contain {weight}, replaced by invb, t2 and none.
Per policy: the checkpoint (also every --val-every steps; --resume continues from it), <out>.csv with the loss of
every step (the matching loss of the full history at the chosen currents) and <out>_val.csv with, every --val-every
steps on fixed held-out cells: our bound in nats (path bound with the learned prior velocity, 64 flow times) for the
policy and for uniformly random currents on the same cells and noise, and the mean and the spread across cells of the
current of every sweep.
--fixed trains a design that ignores the history instead of a policy: one current per sweep, the same for every
cell, started uniformly in the range (by --seed) and updated with the same surrogate.
--config file.yaml sets the defaults of the arguments (runs/configs/hh).

    python runs/scripts/training/train_hh_policy.py --config runs/configs/hh/policy_final.yaml \
        --flow-ckpt checkpoints/hh_runs/r10/tc_b256_k32/flow.pt --fd-step 1.0 --match-weight inv_b t_squared none \
        --out "checkpoints/hh_runs/r10/tc_b256_k32/final_{weight}_lr1e-3_h10_q5.pt"
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from flow_bed.config import parse_args
from flow_bed.hh import (
    FixedDesign,
    continue_rollout,
    eps_of,
    load_flow,
    matching_draws,
    network_input,
    rollout,
    theta_to_z,
)
from flow_bed.models.flow_matching import MLP
from flow_bed.simulators import hh

WEIGHT_NAMES = {"inv_b": "invb", "t_squared": "t2", "none": "none"}
VAL_M = 64  # flow times per cell of the validation bound


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--flow-ckpt", type=Path, default=None, help="required, as a flag or in the config")
    p.add_argument("--out", type=str, required=True, help="checkpoint; with several weights it contains {weight}")
    p.add_argument("--policy-term", choices=["sum", "final"], default="final")
    p.add_argument("--sweeps", type=int, default=5)
    p.add_argument("--fd-step", type=float, default=None, help="finite-difference step in the current, uA/cm^2")
    p.add_argument("--match-weight", choices=list(WEIGHT_NAMES), nargs="+", default=["inv_b"])
    p.add_argument("--flow-times", type=int, default=32)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.02, help="share of the steps used for the warm-up to --lr")
    p.add_argument("--fixed", action="store_true",
                   help="no policy network: one learned current per sweep, the same for every cell")
    p.add_argument("--detach-history", action="store_true",
                   help="the slope leaves out the reaction of the policy in the later sweeps (input detached)")
    p.add_argument("--policy-hidden-dims", type=int, nargs="+", default=[128, 128, 128, 128])
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-cells", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--resume", action="store_true", help="continue from the checkpoints of --out if they exist")
    p.add_argument("--seed", type=int, default=42)
    args = parse_args(p)
    if args.flow_ckpt is None or args.fd_step is None:
        p.error("--flow-ckpt and --fd-step are required (as flags or in the config)")
    attach = not (args.detach_history or args.fixed)  # a fixed design does not react to the history
    weights = list(dict.fromkeys(args.match_weight))
    if len(weights) > 1 and "{weight}" not in args.out:
        p.error("--out must contain {weight} when several weights are trained")
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)

    prior, guidance, fcfg = load_flow(args.flow_ckpt, dev)
    enc, rng, Q, B, M = guidance.encoder, fcfg["current_range"], args.sweeps, args.batch, args.flow_times
    assert Q <= fcfg["Q"], f"the flow was trained on histories of up to {fcfg['Q']} sweeps"
    assert 0 < args.fd_step < rng[1] - rng[0]
    outs = {w: Path(args.out.replace("{weight}", WEIGHT_NAMES[w])) for w in weights}
    cfgs = {w: {**vars(args), "flow_ckpt": str(args.flow_ckpt), "out": str(outs[w]), "match_weight": w,
                "model": "hh", "current_range": rng} for w in weights}
    nets = {w: (FixedDesign(Q) if args.fixed else MLP(enc.out_dim, list(args.policy_hidden_dims), 1, "silu")).to(dev)
            for w in weights}
    opts = {w: torch.optim.Adam(nets[w].parameters(), lr=args.lr) for w in weights}
    scheds = {w: torch.optim.lr_scheduler.OneCycleLR(opts[w], max_lr=args.lr, div_factor=20.0, final_div_factor=20.0,
                                                     total_steps=args.steps, pct_start=args.warmup) for w in weights}
    start = 0
    if args.resume and all(o.exists() for o in outs.values()):
        cks = {w: torch.load(outs[w], map_location=dev) for w in weights}
        start = min(ck["step"] for ck in cks.values())
        assert all(ck["step"] == start for ck in cks.values()), "the checkpoints of --out are at different steps"
        for w, ck in cks.items():
            nets[w].load_state_dict(ck["policy"]), opts[w].load_state_dict(ck["opt"])
            scheds[w].load_state_dict(ck["sched"])
        print(f"resumed from step {start}", flush=True)
    for o in outs.values():
        o.parent.mkdir(parents=True, exist_ok=True)

    def save(step):
        for w in weights:
            torch.save({"config": cfgs[w], "policy": nets[w].state_dict(), "opt": opts[w].state_dict(),
                        "sched": scheds[w].state_dict(), "step": step}, outs[w])

    def match_loss(weight, hist, dr):
        """Matching loss per history: hist (R, B, out), the draws of the B cells -> (R, B)."""
        out = []
        for s in range(0, hist.shape[0], 8):
            hs = hist[s : s + 8]
            R = hs.shape[0]
            x, t, r = (dr[k].repeat(R, 1) for k in ("x", "t", "r"))
            w = guidance(x, t[:, 0], hs[:, None].expand(R, M, B, -1).reshape(R * M * B, -1))
            if weight == "inv_b":
                per = dr["inv_b"].repeat(R, 1) * (w**2 - 2 * r * w)
            else:
                per = (t**2 if weight == "t_squared" else 1.0) * (r - w) ** 2
            out.append(per.sum(-1).view(R, M, B).mean(1))
        return torch.cat(out)

    def pool(toks):
        return enc.pool(torch.cat(toks, 1))

    # validation: fixed cells, noise, flow times and random currents
    nv = args.val_cells
    vth = hh.sample_prior(nv, device=dev, seed=10_000_019)
    vz = theta_to_z(vth)
    vgen = torch.Generator(device=dev).manual_seed(7)
    v_rand = rng[0] + (rng[1] - rng[0]) * torch.rand(nv, Q, generator=vgen, device=dev)

    @torch.no_grad()
    def val_bound(hist):
        """Our bound (nats, learned prior velocity) on the validation cells for hist (nv, out)."""
        dr = matching_draws(prior, vz, VAL_M, torch.Generator(device=dev).manual_seed(11))
        _, h = guidance.w_and_h(dr["x"], dr["t"][:, 0], hist.repeat(VAL_M, 1))
        return (dr["t"] * (2 * dr["r"] * h - dr["c"] * h**2)).sum(-1).mean().item()

    with torch.no_grad():
        toks = [enc.tokens(network_input(hh.observe(vth, v_rand[:, s], seed=900_000_000 + 2 * s), fcfg)[:, None],
                           eps_of(v_rand[:, s], rng)[:, None]) for s in range(Q)]
        rand_bound = val_bound(pool(toks))
    term = args.policy_term + ("" if attach else " with the history detached")
    print(f"currents [{rng[0]:g}, {rng[1]:g}], {Q} sweeps, term {term}, fd step {args.fd_step:g}, "
          f"weights {' '.join(weights)}; validation bound of random currents {rand_bound:.3f} nats", flush=True)

    files, logs, vals = [], {}, {}
    for w in weights:
        for suffix, table, header in ((".csv", logs, ["step", "loss", "lr", "seconds"]),
                                      ("_val.csv", vals, ["step", "bound", "bound_random", "mean_I_per_sweep",
                                                          "sd_I_across_cells_per_sweep"])):
            f = open(outs[w].with_name(outs[w].stem + suffix), "a" if start > 0 else "w", newline="")  # noqa: SIM115
            files.append(f)
            table[w] = csv.writer(f)
            if start == 0:
                table[w].writerow(header)

    def write_val(step):
        with torch.no_grad():
            ro = rollout(nets, enc, fcfg, vth, Q, 900_000_000)
        line = []
        for w in weights:
            I = torch.stack(ro[w]["I"], 1)
            b = val_bound(pool(ro[w]["tok"]))
            vals[w].writerow([step, f"{b:.5f}", f"{rand_bound:.5f}", " ".join(f"{v:.3f}" for v in I.mean(0).tolist()),
                              " ".join(f"{v:.3f}" for v in I.std(0).tolist())])
            line.append(f"{WEIGHT_NAMES[w]} {b:.3f}")
        for f in files:
            f.flush()
        print(f"  val step {step}: bound (nats) " + "  ".join(line) + f"  | random {rand_bound:.3f}", flush=True)

    pairs = [(s, n) for s in range(Q) for n in (range(s + 1, Q + 1) if args.policy_term == "sum" else [Q])]
    fd = {w: args.fd_step for w in weights}
    steps = args.steps if args.max_steps is None else min(args.steps, start + args.max_steps)
    t0 = time.time()
    if start == 0:
        write_val(0)
    for step in range(start, steps):
        seed = args.seed * 1_000_003 + 2 * Q * step + 20_000_000
        theta = hh.sample_prior(B, device=dev, seed=seed)
        with torch.no_grad():
            dr = matching_draws(prior, theta_to_z(theta), M)
        ro = rollout(nets, enc, fcfg, theta, Q, seed, fd)
        br = continue_rollout(nets, enc, fcfg, theta, ro, Q, seed) if attach else None
        for w in weights:
            st = ro[w]
            with torch.no_grad():
                Hp, Hm = (torch.stack([pool(st["tok"][:s] + [st[tag][s]]
                                            + (br[w][tag][s][: n - s - 1] if br else st["tok"][s + 1 : n]))
                                       for s, n in pairs]) for tag in ("tok_p", "tok_m"))
                L = match_loss(w, torch.cat([Hp, Hm, pool(st["tok"])[None]]), dr)
                d = torch.nan_to_num(L[: len(pairs)] - L[len(pairs) : -1])
            loss = sum((d[i] / st["width"][s] * st["I"][s]).mean() for i, (s, n) in enumerate(pairs))
            opts[w].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nets[w].parameters(), max_norm=5.0)
            lr = opts[w].param_groups[0]["lr"]
            opts[w].step()
            scheds[w].step()
            logs[w].writerow([step, f"{L[-1].mean().item():.6g}", f"{lr:.6g}", f"{time.time() - t0:.1f}"])
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{args.steps}  {(time.time() - t0) / (step + 1 - start):.2f} s/step  "
                  f"peak mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB", flush=True)
        if (step + 1) % args.val_every == 0 or step + 1 == steps:
            save(step + 1)
            write_val(step + 1)
    if args.max_steps is not None and steps > start:
        el = (time.time() - t0) / (steps - start)
        print(f"SMOKE {steps - start} steps, {el:.2f} s/step; full {args.steps} steps -> {el * args.steps / 3600:.1f} h; "
              f"peak mem {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GB", flush=True)
    for f in files:
        f.close()
    print(f"done: step {steps} of {args.steps}", flush=True)


if __name__ == "__main__":
    main()
