"""Persistent dense propagators for the fixed finite-element PDE discretization."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch


class DensePDEOperators:
    """Cache A_prior^-1 and P^k, where P = (M_t + dt K)^-1 M_t.

    Files contain column-vector operators in float32. Assembly and blocked LU
    solves and powers use float64; powers are formed on the requested device. The hash
    includes the actual assembled matrices and mesh ordering, not just options.
    Only operators used by a call are transferred to its device and retained.
    """

    def __init__(self, sim, cache_dir):
        self.sim = sim
        digest = hashlib.sha256(b"flow_bed_dense_pde_v2_float64_powers")
        for array in (sim.mesh.p, sim.mesh.t, np.array([sim.dt, sim.terminal_time])):
            digest.update(np.ascontiguousarray(array).tobytes())
        for matrix in (sim._time_mass, sim.transport_operator, sim.prior_operator):
            matrix = matrix.tocsr()
            for array in (matrix.indptr, matrix.indices, matrix.data):
                digest.update(np.ascontiguousarray(array).tobytes())
        self.fingerprint = digest.hexdigest()
        self.directory = Path(cache_dir).expanduser() / self.fingerprint[:20]
        self._resident = {}
        self._ready = False
        self._build_bins()

    @staticmethod
    def _save(value, path):
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save(value, temporary)
        temporary.replace(path)

    @torch.no_grad()
    def prepare(self, device="cpu"):
        if self._ready:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        # Serializes concurrent first users of the same cache; a partial build
        # is never mistaken for a completed cache.
        import fcntl

        with (self.directory / "build.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = self.directory / "manifest.json"
            if manifest.exists():
                metadata = json.loads(manifest.read_text())
                if metadata["fingerprint"] != self.fingerprint:
                    raise ValueError(
                        "Dense PDE cache fingerprint does not match the discretization"
                    )
                self._ready = True
                return
            n = int(self.sim.dim)
            first = self.directory / "step_float64.pt"
            prior_path = self.directory / "prior_inverse.pt"
            if first.exists() and prior_path.exists():
                step = torch.load(first, map_location=device)
            else:
                step = np.empty((n, n), dtype=np.float64)
                prior = np.empty((n, n), dtype=np.float32)
                for start in range(0, n, 128):
                    stop = min(start + 128, n)
                    rhs = self.sim._time_mass[:, start:stop].toarray()
                    step[:, start:stop] = self.sim._step_factor.solve(rhs)
                    identity = np.zeros((n, stop - start))
                    identity[np.arange(start, stop), np.arange(stop - start)] = 1
                    prior[:, start:stop] = self.sim._prior_factor.solve(identity)
                self._save(torch.from_numpy(prior), prior_path)
                self._save(torch.from_numpy(step), first)
                del prior
                step = torch.from_numpy(step).to(device)
            power = step
            steps = len(self.sim.times) - 1
            for k in range(1, steps + 1):
                path = self.directory / f"transition_{k:04d}.pt"
                if k > 1:
                    power = step @ power
                if not path.exists():
                    self._save(power.float().cpu(), path)
                if k % 10 == 0 or k == steps:
                    print(f"[PDE cache] stored {k}/{steps} full transition operators", flush=True)
            metadata = {
                "fingerprint": self.fingerprint,
                "dim": n,
                "dt": self.sim.dt,
                "steps": steps,
                "dtype": "float32",
                "build_dtype": "float64",
                "orientation": "column: u_k = P^k @ u_0",
            }
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(manifest)
            self._ready = True

    def tensor(self, name, like):
        self.prepare(like.device)
        key = (name, like.device, like.dtype)
        if key not in self._resident:
            value = torch.load(self.directory / f"{name}.pt", map_location="cpu", mmap=True)
            self._resident[key] = value.to(device=like.device, dtype=like.dtype)
        return self._resident[key]

    def prior(self, rhs):
        return rhs @ self.tensor("prior_inverse", rhs).T

    def states(self, initial, indices):
        return torch.stack(
            [
                initial if k == 0 else initial @ self.tensor(f"transition_{k:04d}", initial).T
                for k in indices
            ],
            dim=1,
        )

    def _build_bins(self):
        """Small exact triangle candidate lists, indexed by uniform spatial bins."""
        vertices = self.sim.mesh.p[:, self.sim.mesh.t].transpose(2, 1, 0)
        self.bin_count = max(4, int(np.ceil(np.sqrt(len(vertices) / 4))))
        low = np.floor((vertices.min(1) - 1e-10) * self.bin_count).astype(int)
        high = np.floor((vertices.max(1) + 1e-10) * self.bin_count).astype(int)
        low, high = low.clip(0, self.bin_count - 1), high.clip(0, self.bin_count - 1)
        bins = [[] for _ in range(self.bin_count**2)]
        for cell, (a, b) in enumerate(zip(low, high)):
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    bins[x * self.bin_count + y].append(cell)
        self.candidates = np.full((len(bins), max(map(len, bins))), -1, dtype=np.int64)
        for i, cells in enumerate(bins):
            self.candidates[i, : len(cells)] = cells

    def locate(self, coordinates):
        """Locate cells on-device; interpolation itself uses the original coordinates."""
        points = coordinates.detach().reshape(-1, 2).double().clone()
        tolerance = 4 * torch.finfo(coordinates.dtype).eps
        for axis, edges in enumerate(
            ((0.0, 1.0, 0.25, 0.5, 0.6, 0.75), (0.0, 1.0, 0.15, 0.4, 0.6, 0.85))
        ):
            for edge in edges:
                points[:, axis] = torch.where(
                    (points[:, axis] - edge).abs() <= tolerance, edge, points[:, axis]
                )
        bins = (points * self.bin_count).floor().long().clamp(0, self.bin_count - 1)
        candidates = self.sim._tensor("triangle_bins", self.candidates, points).long()
        cells = candidates[bins[:, 0] * self.bin_count + bins[:, 1]]
        origins = self.sim._tensor("origins", self.sim._origins, points)[cells.clamp_min(0)]
        inverse = self.sim._tensor("inverse_edges", self.sim._inverse_edges, points)[
            cells.clamp_min(0)
        ]
        local = (inverse @ (points[:, None] - origins)[..., None]).squeeze(-1)
        weights = torch.cat((1 - local.sum(-1, keepdim=True), local), dim=-1)
        valid = (cells >= 0) & (weights >= -1e-9).all(-1)
        if not valid.any(-1).all():
            raise ValueError("sensor coordinates must lie outside the buildings")
        return cells.gather(1, valid.long().argmax(-1, keepdim=True)).squeeze(1)

    def observe(self, theta, eps, nodes, weights, lower, fraction):
        # Exact grid times need only their own operator unless time derivatives
        # are requested. Off-grid times retain the sparse solver's linear interpolation.
        needs_right = (
            torch.ones_like(fraction, dtype=torch.bool) if eps.requires_grad else fraction != 0
        )
        needed = torch.unique(torch.cat((lower, lower[needs_right] + 1)))
        states = self.states(theta.square(), needed.tolist())
        lookup = torch.zeros(len(self.sim.times), device=theta.device, dtype=torch.long)
        lookup[needed] = torch.arange(len(needed), device=theta.device)
        batch = torch.arange(len(theta), device=theta.device).repeat_interleave(eps.shape[1])
        left = (states[batch[:, None], lookup[lower, None], nodes] * weights).sum(-1)
        upper = torch.where(needs_right, lower + 1, lower)
        right = (states[batch[:, None], lookup[upper, None], nodes] * weights).sum(-1)
        return torch.lerp(left, right, fraction).reshape(*eps.shape[:2], 1)
