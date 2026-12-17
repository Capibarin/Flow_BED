"""Posterior quality of Hodgkin-Huxley flows on the same held-out cells and histories (paired across flows).

Histories: the first q stored sweeps of each held-out cell of --data (uniformly random currents, the training
distribution), q = 1..Q. Metrics, per q and averaged over q ("all"):
  gain      E[log q(z_true | h) - log p(z_true)] nats (information gained; it ranks posteriors: a higher gain is a
            lower E[KL(true posterior || q)] by the same amount). Paired difference to the first flow +- s.e.
  coverage  how often the true value lies in the central 50 / 80 / 95% posterior interval, averaged over the 8
            parameters (ideal = the level; lower = overconfident)
  sd, err   per parameter: posterior sd / prior sd (median over cells) and RMS error of the posterior mean / prior sd,
            both in the unit box u (prior: 1 and 1)
  pp        posterior predictive distance: simulate posterior samples at the history's currents and take the RMS
            difference to the observed features (standardised with the held-out cells' own mean and sd); next to it
            the same for the true cell with new noise (floor) and for prior cells (ceiling)
The ODE is solved with rk4 and --n-steps steps (default 200: with 50 the gain of a good posterior comes out more than
a nat too low, and the adaptive solver can stall on these flows).

    python runs/scripts/evaluation/eval_hh_posterior.py --data checkpoints/hh_runs/r10/data \
        --flows k32=checkpoints/hh_runs/r10/tc_b256_k32/flow.pt --out-json checkpoints/hh_runs/r10/eval_posterior.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from flow_bed.hh import (
    ba_gain,
    data_range,
    eps_of,
    load_flow,
    load_split,
    network_input,
    theta_to_z,
)
from flow_bed.hh.builders import log_features, theta_to_u, u_to_theta, z_to_u
from flow_bed.models import PosteriorSampler
from flow_bed.simulators import hh

PRIOR_SD_U = 1 / math.sqrt(12.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--flows", nargs="+", required=True, help="NAME=CKPT ...; the first is the reference")
    p.add_argument("--data", type=Path, required=True, help="folder of make_hh_data.py (its test split is used)")
    p.add_argument("--cells", type=int, default=2000)
    p.add_argument("--calib", type=int, default=500, help="cells of the coverage, sd and error (a multiple of 100)")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--pp-cells", type=int, default=200)
    p.add_argument("--pp-samples", type=int, default=16)
    p.add_argument("--solver", default="rk4")
    p.add_argument("--n-steps", type=int, default=200)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    assert args.calib % 100 == 0
    dev = torch.device("cuda")
    flows = dict(f.split("=", 1) for f in args.flows)
    rng = data_range(args.data)
    theta, I, y_raw = load_split(args.data, "test", dev, args.cells)
    z, u_true, eps = theta_to_z(theta), theta_to_u(theta), eps_of(I, rng)
    # the same sweeps standardised by the held-out cells themselves (no flow involved), for the predictive check
    yl = log_features(y_raw)
    b_mean, b_sd = yl.reshape(-1, yl.shape[-1]).mean(0), yl.reshape(-1, yl.shape[-1]).std(0)
    y_std = (yl - b_mean) / b_sd

    def pp_distance(th, q, n):
        """th (n, s, 8) -> median over cells of the mean RMS feature distance to the observed first q sweeps."""
        s = th.shape[1]
        ysim = hh.observe(th[:, :, None].expand(n, s, q, 8).reshape(-1, 8),
                          I[:n, None, :q].expand(n, s, q).reshape(-1), seed=4321 + q)
        d = ((log_features(ysim) - b_mean) / b_sd).reshape(n, s, q, -1) - y_std[:n, None, :q]
        return float(torch.nan_to_num(d).pow(2).mean((2, 3)).sqrt().mean(1).median())

    out, gains, base_pp = {}, {}, {}
    for name, path in flows.items():
        t0 = time.time()
        prior, guidance, cfg = load_flow(path, dev)
        assert cfg["current_range"] == rng, f"{path} is for currents {cfg['current_range']}, the data for {rng}"
        Q = cfg["Q"]
        y = network_input(y_raw, cfg)
        sampler = PosteriorSampler(prior, guidance, solver=args.solver, n_steps=args.n_steps, divergence="exact")
        r = {"coverage": {}, "sd": {}, "err": {}, "pp": {}}
        g_all = []
        for q in range(1, Q + 1):
            torch.manual_seed(args.seed + q)
            with torch.no_grad():
                h = guidance.encoder(y[:, :q], eps[:, :q])
                g_all.append(ba_gain(sampler, z, h).cpu())
                zs = torch.cat([sampler.sample(args.samples, h[i : i + 100]) for i in range(0, args.calib, 100)])
            rank = (zs < z[: args.calib, None]).float().mean(1)  # (calib, 8)
            r["coverage"][q] = {lv: float(((rank > (1 - lv) / 2) & (rank < (1 + lv) / 2)).float().mean())
                                for lv in (0.5, 0.8, 0.95)}
            us = z_to_u(zs)
            r["sd"][q] = (us.std(1) / PRIOR_SD_U).median(0).values.tolist()
            r["err"][q] = (((us.mean(1) - u_true[: args.calib]) / PRIOR_SD_U) ** 2).mean(0).sqrt().tolist()
            if q in (1, Q):
                n, s = args.pp_cells, args.pp_samples
                r["pp"][q] = pp_distance(u_to_theta(us[:n, :s].clamp(0, 1)), q, n)
                if q not in base_pp:
                    base_pp[q] = {"floor": pp_distance(theta[:n, None].expand(n, s, 8), q, n),
                                  "ceiling": pp_distance(hh.sample_prior(n * s, dev, seed=77).reshape(n, s, 8), q, n)}
        G = torch.stack(g_all, 1)  # (cells, Q)
        gains[name] = G
        r["gain"] = {**{q: float(G[:, q - 1].mean()) for q in range(1, Q + 1)}, "all": float(G.mean())}
        r["gain_se"] = {**{q: float(G[:, q - 1].std() / math.sqrt(len(G))) for q in range(1, Q + 1)},
                        "all": float(G.mean(1).std() / math.sqrt(len(G)))}
        out[name] = r
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
        del prior, guidance, sampler

    ref = next(iter(flows))
    Q = gains[ref].shape[1]
    print(f"\n=== random currents in [{rng[0]:g}, {rng[1]:g}], {args.cells} held-out cells, {args.solver} "
          f"{args.n_steps} steps ===")
    print("gain (nats)       " + "".join(f"   q={q}  " for q in range(1, Q + 1)) + "    all   | diff to ref (all) +- s.e.")
    for name, G in gains.items():
        d = G.mean(1) - gains[ref].mean(1)
        out[name]["diff_all"], out[name]["diff_all_se"] = float(d.mean()), float(d.std() / math.sqrt(len(d)))
        print(f"  {name:16s}" + "".join(f"{G[:, q - 1].mean():8.2f}" for q in range(1, Q + 1)) + f"{G.mean():9.2f}"
              + f"   | {d.mean():+.2f} +- {d.std() / math.sqrt(len(d)):.2f}")
    print("coverage of the 50 / 80 / 95% intervals (mean over parameters)")
    for name in flows:
        c = out[name]["coverage"]
        print(f"  {name:16s}" + "   ".join(f"q={q}: {c[q][0.5]:.2f}/{c[q][0.8]:.2f}/{c[q][0.95]:.2f}"
                                           for q in (1, 3, Q) if q in c))
    for q in (1, Q):
        print(f"posterior sd / prior sd at q = {q}  [{', '.join(hh.NAMES)}]")
        for name in flows:
            print(f"  {name:16s}" + " ".join(f"{v:6.3f}" for v in out[name]["sd"][q]))
        print(f"error of the posterior mean / prior sd at q = {q}")
        for name in flows:
            print(f"  {name:16s}" + " ".join(f"{v:6.3f}" for v in out[name]["err"][q]))
    print("posterior predictive distance (floor = true cell re-simulated, ceiling = prior cells)")
    for name in flows:
        print(f"  {name:16s}" + "   ".join(
            f"q={q}: {out[name]['pp'][q]:.3f} (floor {base_pp[q]['floor']:.3f}, ceiling {base_pp[q]['ceiling']:.3f})"
            for q in (1, Q)))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "current_range": rng, "flows": out,
                       "pp_baselines": base_pp}, f, indent=1)


if __name__ == "__main__":
    main()
