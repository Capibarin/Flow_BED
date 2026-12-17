"""Simulated Hodgkin-Huxley sweeps for the posterior training and the evaluations (generated once per current range).

Each prior cell gets --sweeps sweeps with step currents drawn uniformly from the current range, each observed as the
20 features of flow_bed.simulators.hh (intrinsic and measurement noise). Written to --out:
  <split>_theta.pt (N, 8)   <split>_I.pt (N, S)   <split>_y.pt (N, S, 20) raw features   range.json
The range of a folder is fixed by its first split; another range for the same folder is an error.

    python runs/scripts/training/make_hh_data.py --out checkpoints/hh_runs/r10/data --current-range 0 10 \
        --split train --cells 500000 --seed 100
    python runs/scripts/training/make_hh_data.py --out checkpoints/hh_runs/r10/data --current-range 0 10 \
        --split test --cells 20000 --seed 200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from flow_bed.simulators import hh


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--current-range", type=float, nargs=2, required=True, metavar=("LO", "HI"), help="uA/cm^2")
    p.add_argument("--split", required=True)
    p.add_argument("--cells", type=int, required=True)
    p.add_argument("--sweeps", type=int, default=16)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--chunk-rows", type=int, default=100_000, help="sweeps per simulator call")
    args = p.parse_args()
    dev = torch.device("cuda")
    lo, hi = args.current_range
    assert hi > lo
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out / "range.json"
    if meta.exists():
        with open(meta) as f:
            old = json.load(f)["current_range"]
        assert list(old) == [lo, hi], f"{args.out} holds data for currents {old}, not [{lo}, {hi}]"
    else:
        with open(meta, "w") as f:
            json.dump({"current_range": [lo, hi]}, f)

    S = args.sweeps
    theta = hh.sample_prior(args.cells, seed=args.seed)
    g = torch.Generator().manual_seed(args.seed + 1)
    I = lo + (hi - lo) * torch.rand(args.cells, S, generator=g)

    per_chunk = max(1, args.chunk_rows // S)
    ys, t0 = [], time.time()
    for c0 in range(0, args.cells, per_chunk):
        th = theta[c0 : c0 + per_chunk].to(dev).repeat_interleave(S, 0)
        y = hh.observe(th, I[c0 : c0 + per_chunk].to(dev).reshape(-1), seed=args.seed * 1000 + 2 * c0)
        ys.append(y.reshape(-1, S, hh.OBS_DIM).cpu())
        print(f"{args.split}: {min(c0 + per_chunk, args.cells)} / {args.cells} cells  ({time.time() - t0:.0f}s)",
              flush=True)
    y = torch.cat(ys)
    bad = (~torch.isfinite(y)).any(-1).float().mean().item()
    print(f"{args.split}: y {tuple(y.shape)}, currents [{lo:g}, {hi:g}], sweeps with non-finite values {bad:.5f}",
          flush=True)
    torch.save(theta, args.out / f"{args.split}_theta.pt")
    torch.save(I, args.out / f"{args.split}_I.pt")
    torch.save(y, args.out / f"{args.split}_y.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
