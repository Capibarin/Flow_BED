"""Settings of the iDAD baseline scripts, validated with flow_bed's config loader (every field required, unknown keys
are errors; see ``flow_bed.config``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from flow_bed.config import ScriptConfig


class IDADConfig(ScriptConfig):
    """baselines/idad/train.py."""

    # flow_bed simulator name, as in the flow configs (pharmacokinetic, location_finding, sir, ...)
    simulator: str
    # extra keys for flow_bed.pipeline.builders.build_sim (e.g. sigma, m); {} = defaults
    sim_settings: dict[str, Any]
    out: Path  # checkpoint (design network + critic)
    log_csv: Path | None  # one row per training step; null = none
    eval_csv: Path | None  # one row per evaluation; null = none
    T: int  # experiments per rollout
    mi_estimator: Literal["infonce", "nwj", "spce"]  # spce = DAD (explicit likelihood, no critic)
    spce_L: int | None  # contrastive samples of spce; null iff mi_estimator is not spce
    # design network pooling (the critic always uses attention)
    design_arch: Literal["sum", "attention"]
    # what the networks see of a design: u = the design network's unconstrained output (iDAD), design = the
    # simulator's design row (needed when that is not a function of u alone, e.g. atmospheric source: position, time)
    net_input: Literal["u", "design"]
    first_design: float  # initial value of the learned first u; iDAD: 2
    hidden_dim: int  # iDAD: 512
    encoding_dim: int  # iDAD: 32
    attn_layers: int  # iDAD: 2
    attn_heads: int  # iDAD: 8
    num_steps: int  # iDAD PK: 100000
    batch: int  # iDAD PK: 1024 (InfoNCE / NWJ: batch - 1 contrastive samples)
    lr: float  # Adam, both networks; iDAD PK: 1e-4
    gamma: float  # ReduceLROnPlateau factor; iDAD PK: 0.8 (InfoNCE), 0.5 (NWJ)
    patience: int  # ReduceLROnPlateau patience in plateau checks; iDAD: 5
    anneal_every: int  # steps between plateau checks (on a fresh batch, no gradients); iDAD: 400
    # first fraction of steps: critic only, on random designs; iDAD: 0.05 (0 for spce)
    critic_warmup_frac: float
    random_design_range: float  # warm-up designs u ~ U(-r, r); iDAD: 5
    # steps between sPCE / sNMC evaluations on fixed rollouts; null = only at the end
    eval_every: int | None
    eval_batch: int
    eval_L: int  # contrastive samples of the evaluation sPCE / sNMC
    ckpt_every: int  # steps
    seed: int
    device: str


class IDADEvalConfig(ScriptConfig):
    """baselines/idad/evaluate.py."""

    ckpt: Path  # from baselines/idad/train.py
    T: list[int] | None  # rollout lengths to evaluate; null = the trained T
    n_rollout: int
    L: int  # contrastive samples of sPCE / sNMC
    seed: int
    device: str
    out_json: Path | None  # results; null = print only
