"""Settings of the RL-BOED baseline scripts, validated with flow_bed's config loader (every field required, unknown
keys are errors; see ``flow_bed.config``). Defaults quoted from RL-BOED (github.com/csiro-mlai/RL-BOED,
``Experiments/Adaptive_Source_SAC.py`` and its README command for the source-location experiment)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flow_bed.config import ScriptConfig


class RLBOEDConfig(ScriptConfig):
    """baselines/rlboed/train.py."""

    # flow_bed simulator name (needs a design_box and log_likelihood: pharmacokinetic, location_finding, ...)
    simulator: str
    # extra keys for flow_bed.pipeline.builders.build_sim; {} = defaults
    sim_settings: dict[str, Any]
    out: Path  # checkpoint (policy + Q ensemble)
    log_csv: Path | None  # one row per epoch; null = none
    eval_csv: Path | None  # one row per evaluation; null = none
    T: int  # experiments per episode (RL-BOED's budget)
    n_contrastive: int  # L of the sPCE reward, drawn once per episode; RL-BOED source: 1e5
    n_parallel: int  # episodes collected per epoch; RL-BOED: 100
    n_epochs: int  # RL-BOED source: 20001
    grad_steps_per_epoch: int  # RL-BOED: 64
    minibatch: int  # transitions per gradient step; RL-BOED: 4096
    buffer_capacity: int  # replay buffer (transitions, FIFO); RL-BOED source: 1e6
    min_buffer_size: int  # no updates before the buffer holds this many transitions; RL-BOED: 1e5
    discount: float  # RL-BOED source / CES: 0.9 (1 makes the return exactly the sPCE)
    polyak_tau: float  # target-network averaging; RL-BOED source: 1e-3
    pi_lr: float  # RL-BOED source: 1e-4
    qf_lr: float  # RL-BOED source: 3e-4
    alpha_lr: float  # entropy temperature; garage's SAC uses the policy lr
    init_log_alpha: float  # garage: 0 (alpha = 1)
    target_entropy: float | None  # null = -(action dim) (garage's default)
    ens_size: int  # REDQ ensemble N; RL-BOED source: 2
    M: int  # REDQ: target min over a random subset of M of the N target Qs; RL-BOED: 2
    encoder_sizes: list[int]  # hidden layers of the (design, y) encoder; RL-BOED: [128, 128]
    encoding_dim: int  # RL-BOED: 64
    emitter_sizes: list[int]  # hidden layers after the pooled encoding; RL-BOED: [128, 128]
    init_std: float  # RL-BOED: sqrt(1/3)
    log_std_min: float  # RL-BOED: -20
    log_std_max: float  # RL-BOED: 0
    # epochs between sPCE / sNMC evaluations (stochastic and deterministic policy) on fixed rollouts; null = end only
    eval_every: int | None
    eval_batch: int
    eval_L: int  # contrastive samples of the evaluation sPCE / sNMC
    ckpt_every: int  # epochs
    seed: int
    device: str


class RLBOEDEvalConfig(ScriptConfig):
    """baselines/rlboed/evaluate.py."""

    ckpt: Path  # from baselines/rlboed/train.py
    T: list[int] | None  # rollout lengths to evaluate; null = the trained T
    deterministic: bool  # designs tanh(mean) instead of samples of the policy
    n_rollout: int
    L: int  # contrastive samples of sPCE / sNMC
    seed: int
    device: str
    out_json: Path | None  # results; null = print only
