"""Settings of the training scripts, one pydantic model per script (loaded by ``flow_bed.config``).

No field has a default: every setting must be in the script's YAML config (``runs/configs``). ``X | None`` fields
may be ``null``; the comment says what null means. The exceptions are ``PolicyConfig.no_weighting``,
``PolicyConfig.policy_term``, ``PolicyConfig.greedy`` and ``PolicyConfig.detach_previous_design`` (optional; defaults
false, final, false and true).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from flow_bed.config import ScriptConfig

Activation = Literal["silu", "selu"]
Encoder = Literal["deepsets", "attention"]
BoundType = Literal["radial", "coord"]  # radial: |eps| < s; coord: each coordinate in (-s, s)
EvalMetric = Literal["eig_div", "eig_j", "j_bound", "ba", "spce", "snmc", "true_eig"]  # flow_bed.pipeline.policy_eval.METRICS
PolicyTerm = Literal["sum", "final", "final_random"]
PolicyLossTerm = Literal["sum", "sum_fixed", "final", "final_random"]  # train_policy.py (sum_fixed: not in the joint script)


class FlowConfig(ScriptConfig):
    """runs/scripts/training/train_flow.py: prior flow, then history encoder + guidance on random designs."""

    out: Path
    Q: int  # maximum scalar observations
    q_min: int
    epochs: int
    prior_epochs: int | None  # epochs for the prior; null = epochs
    normalize_y: bool  # standardise y in the history encoder
    normalization_samples: int  # samples for the y standardisation
    param: Literal["w", "h"]  # guidance output parametrisation
    loss_weight: Literal["none", "t_squared", "t_over_c", "t_over_c_expanded"]  # guidance loss weight in flow time t
    weight_cap: float | None  # upper limit of the guidance loss weight; null = none
    flow_times: int  # flow times per history in the guidance loss (one per slice of [0, 1))
    steps_per_epoch: int
    batch: int
    lr: float
    hidden_dims: list[int]  # prior network
    guidance_hidden_dims: list[int] | None  # null = hidden_dims
    encoder: Encoder
    enc_hidden_dims: list[int]
    embed_dim: int
    attn_layers: int
    attn_heads: int
    attn_ff_dim: int | None  # feed-forward width of the attention layers; null = 2 x embed_dim
    activation: Activation  # activation of all MLPs
    init_prior: Path | None  # use the frozen prior of this checkpoint instead of training one; or null
    init_flow: str | None  # continue from this flow checkpoint (prior, guidance, autoencoder); or null
    prior_only: bool  # train and save the prior alone
    ckpt_every: int | None  # also save the model to out every this many epochs of the guidance's training
    save_epochs: list[int] | None  # guidance epochs at which a copy is kept as <out stem>_epNNNN.pt; null = none
    device: str
    sim_device: str  # device of the simulator
    seed: int


class LocationFindingFlowConfig(FlowConfig):
    """train_flow.py on location finding: y ~ N(log(b + sum_k a / (m + |xi - theta_k|^2)), sigma^2)."""

    simulator: Literal["location_finding"]
    sigma: float  # observation noise std of y
    m: float  # offset in a / (m + |xi - theta_k|^2)


class InversePDEFlowConfig(FlowConfig):
    """train_flow.py on the inverse PDE (flow_bed.simulators.inverse_pde.InversePDE)."""

    simulator: Literal["inverse_pde"]
    mesh: Literal["structured", "paper"]
    mesh_resolution: int  # used only by the structured mesh
    dt: float
    diffusivity: float
    reynolds: float
    flow_direction: int
    prior_mean: float
    gamma: float
    delta: float
    noise_fraction: float
    stabilization: bool
    solver_backend: Literal["sparse", "dense"]
    operator_cache: str  # directory of the dense propagators
    latent_dim: int | None  # flow on a learned latent representation of this size; null = on the full field
    autoencoder: dict[str, Any] | None  # autoencoder settings (flow_bed.pipeline.latent); null = none


class PharmacokineticFlowConfig(FlowConfig):
    """train_flow.py on the iDAD pharmacokinetic model (flow_bed.simulators.pharmacokinetic; constants as in iDAD)."""

    simulator: Literal["pharmacokinetic"]


class SIRFlowConfig(FlowConfig):
    """train_flow.py on the iDAD stochastic SIR model (flow_bed.simulators.sir; constants as in iDAD)."""

    simulator: Literal["sir"]
    n_paths: int  # pre-simulated (theta, path) pairs; the prior is their empirical distribution
    sde_dt: float  # Euler-Maruyama step (iDAD: 0.01)
    save_dt: float  # spacing of the stored path, a multiple of sde_dt; y is interpolated in between
    path_seed: int  # seed of the path bank (the same bank for flow and policy training)


class AtmosphericSourceFlowConfig(FlowConfig):
    """train_flow.py on atmospheric source inversion (flow_bed.simulators.atmospheric_source; Q <= 8 readings)."""

    simulator: Literal["atmospheric_source"]
    motion: Literal["free", "incremental"]  # free: sensor placed anywhere each step; incremental: |step| <= 0.15


class MinfluxFlowConfig(FlowConfig):
    """train_flow.py on iterative MINFLUX localisation (flow_bed.simulators.minflux; Q <= 4 rounds)."""

    simulator: Literal["minflux"]
    Q: int = Field(ge=1, le=4)  # an episode has four rounds
    pattern: Literal["ring", "paper"]  # doughnut rounds: four ring positions, or the paper's centre + three
    counts: Literal["gaussian", "multinomial"]  # gaussian: relaxed (needed to train a policy); multinomial: exact


class LinearGaussianFlowConfig(FlowConfig):
    """train_flow.py on the linear-Gaussian toy (flow_bed.simulators.linear_gaussian; analytic posterior and EIG)."""

    simulator: Literal["linear_gaussian"]
    dim: int  # dimension of theta and of the designs
    noise: float  # observation noise std


# train_flow.py: the settings model is chosen by the config's ``simulator``
FlowSettings = Annotated[
    LocationFindingFlowConfig
    | InversePDEFlowConfig
    | PharmacokineticFlowConfig
    | SIRFlowConfig
    | AtmosphericSourceFlowConfig
    | MinfluxFlowConfig
    | LinearGaussianFlowConfig,
    Field(discriminator="simulator"),
]


class PolicyConfig(ScriptConfig):
    """runs/scripts/training/train_policy.py: the design policy on a frozen flow."""

    flow_ckpt: Path  # frozen flow from train_flow.py
    out: Path
    log_csv: Path | None  # one row per training step (for convergence plots); null = none
    utility: Literal["divergence", "density", "j_loss", "j_bound", "spce"]  # spce: true likelihood, no flow
    spce_L: int | None  # spce utility: contrastive samples per rollout; null for the other utilities
    divergence: Literal["exact", "hutchinson"]  # divergence and density utilities
    prior_field: Literal["learned", "gaussian"]  # j_bound: prior score from the prior network, or analytic for N(0, I)
    no_weighting: bool = False  # j_bound: train on the unweighted FM loss ||r - w||^2 (no omega_tau; JADAI-style);
    # optional. Evaluation and checkpoint selection stay weighted.
    policy_term: PolicyLossTerm = "final"  # which histories the loss scores (optional): final - h_{1:Q}, -EIG of
    # the whole rollout; sum - every prefix h_{1:t} of a rollout of random length q; sum_fixed - every prefix of a
    # rollout of length Q (sum and sum_fixed: flow-time utilities); final_random - h_{1:q} alone with a random q.
    # Evaluation stays on full rollouts of Q.
    greedy: bool = False  # policy_term sum or sum_fixed: the term of step t trains design t alone (one-step
    # gain); needs detach_policy_input and detach_previous_design; optional
    detach_policy_input: bool  # no gradient through the policy's input to earlier designs (with own_encoder: the
    # encoder reads detached data and is still trained)
    detach_previous_design: bool = True  # with detach_policy_input: also detach the previous design order_design
    # builds on (SIR, atmospheric incremental motion, MINFLUX); false keeps that chain and cuts only the policy's input
    # (JADAI); optional
    own_encoder: bool  # the policy has its own history encoder instead of the flow's
    policy_enc_hidden_dims: list[int] | None  # own_encoder only; null = as the flow's encoder
    n_tau: int  # divergence and J utilities: flow times per training step; the loss is their mean
    tau_sampling: Literal["shared", "stratified"]  # shared: each of the n_tau flow times on the whole batch;
    # stratified: per rollout, one flow time in each of the n_tau equal slices of [0, tau_max)
    tau_max: float
    tau_anneal_frac: float
    tau_coarse: list[float] | None  # [A, B]: mix tau ~ Beta(A, B) into U[0, 1]; or null
    tau_mix: list[float]  # [W, N]: tau_coarse schedule
    Q: int  # number of experiments per rollout
    q_min: int  # rollout length at the start of the warm-up ramp to Q
    epochs: int
    steps_per_epoch: int
    batch: int
    lr: float
    policy_hidden_dims: list[int]
    activation: Activation
    design_bound: float | None  # bound s on the designs; null = unbounded (see flow_bed.models.policy)
    bound_type: BoundType
    solver: str  # density utility: ODE solver
    tol: float  # density utility: atol = rtol of adaptive solvers
    n_steps: int  # density utility: steps of fixed-step solvers
    ckpt_every: int  # also save the policy to out every this many epochs
    eval_every: int | None  # evaluate on fixed validation rollouts every this many epochs (and before training);
    # null = never (flow_bed.pipeline.policy_eval)
    eval_batch: int  # validation rollouts
    eval_metrics: list[EvalMetric]  # metrics of each evaluation (flow_bed.pipeline.policy_eval)
    eval_n_tau: int  # flow times of eig_div, eig_j and j_bound (midpoint grid on [0, 1])
    eval_spce_L: int | None  # contrastive samples of spce and snmc (need a likelihood); null if neither is evaluated
    eval_csv: Path | None  # one row per evaluation; null = only printed
    device: str
    seed: int


FinetuneEvalMetric = Literal["j_bound", "eig_j", "eig_div", "spce", "snmc", "true_eig"]  # EvalMetric without ba


class PolicyEvalConfig(ScriptConfig):
    """runs/scripts/evaluation/eval_policy_finetuned.py: fixed policies scored by a posterior fine-tuned on their
    rollouts (J-bound)."""

    policies: list[Path]  # train_policy.py checkpoints; each is evaluated with its own fine-tuned copy of the posterior
    init_flow: Path | None  # pre-trained posterior (train_flow.py checkpoint: simulator, architecture, weights) to
    # start from; null = a new flow built from flow_config
    flow_config: Path | None  # train_flow.py YAML (simulator, architecture) of a new flow; null with init_flow
    prior_steps: int | None  # new flow: training steps of its prior (flow_config's lr and batch); null with init_flow
    Q: int  # experiments per rollout (fine-tuning and evaluation), the same for every policy
    pretrain_steps: int  # step 1: guidance on random histories of q ~ U{pretrain_q_min, ..., Q} designs; 0 = skip
    pretrain_q_min: int
    pretrain_lr: float  # max lr of the one-cycle schedule
    finetune_steps: int  # step 2: guidance on the policy's rollouts of Q experiments, per policy
    finetune_lr: float  # max lr of the one-cycle schedule
    random_fraction: float  # share of each fine-tuning batch with random designs instead of policy rollouts; 0 = none
    batch: int  # histories per training step (pre-training and fine-tuning)
    log_every: int  # print the training loss every this many steps
    eval_every: int | None  # also evaluate during fine-tuning every this many steps (a multiple of log_every); null =
    # only before and after fine-tuning
    eval_metrics: list[FinetuneEvalMetric]  # must contain j_bound; spce, snmc and true_eig (independent of the flow)
    # are computed after fine-tuning only (flow_bed.pipeline.policy_eval)
    prior_field: Literal["learned", "gaussian"]  # prior field of j_bound (gaussian: analytic, theta ~ N(0, I))
    eval_batch: int  # rollouts per validation set
    eval_repeats: int  # independent validation sets; the estimate is their mean, with its standard error
    eval_n_tau: int  # flow times of the flow-time metrics (midpoint grid on [0, 1])
    eval_spce_L: int | None  # contrastive samples of spce and snmc; null if neither is evaluated
    out_dir: Path  # results.json, eval.csv and (save_flows) the fine-tuned flows
    save_flows: bool  # save the pre-trained flow and each policy's fine-tuned flow to out_dir
    device: str
    seed: int


class JointConfig(ScriptConfig):
    """runs/scripts/training/train_lf_joint.py: policy and posterior trained jointly."""

    out: str  # prefix of <out>_flow.pt and <out>_policy.pt
    log_csv: Path | None  # one row per joint training step; or null
    init_flow: Path | None  # start from this trained flow (prior + guidance) instead of pre-training; or null
    sigma: float | None  # observation noise std of y; null = init_flow's (without init_flow: 0.5)
    m: float | None  # offset m in a / (m + |xi - theta_k|^2); null = init_flow's (without init_flow: 1e-4)
    Q: int
    q_min: int
    pre_epochs: int
    joint_epochs: int
    steps_per_epoch: int
    batch: int
    lr_pre: float
    lr_joint: float
    hidden_dims: list[int]  # prior network
    guidance_hidden_dims: list[int]
    param: Literal["w", "h"]
    enc_hidden_dims: list[int]
    embed_dim: int
    policy_hidden_dims: list[int]
    no_detach_policy_input: bool  # let the policy loss backpropagate through the history to earlier designs
    random_mix: float  # weight of the guidance's score loss on random designs during joint training (x q)
    activation: Activation  # activation of all MLPs
    encoder: Encoder
    attn_layers: int
    attn_heads: int
    attn_ff_dim: int | None  # feed-forward width of the attention layers; or null
    design_bound: float | None  # bound s on the designs; null = unbounded
    bound_type: BoundType
    objective: Literal["div", "path"]  # policy term: div = straight conditional path, path = prior-ODE path
    path_steps: int  # RK4 steps of the prior ODE for objective: path
    policy_term: PolicyTerm
    ckpt_every: int
    device: str
    seed: int


class ToyConfig(ScriptConfig):
    """runs/scripts/training/train_toy.py: prior and guidance on the linear-Gaussian toy problem."""

    out: Path
    dim: int
    noise: float
    max_obs: int  # train with 1..max_obs observations per batch
    steps: int
    batch: int
    lr: float
    hidden_dims: list[int]
    activation: Activation  # activation of all MLPs
    device: str
    seed: int


class PolicyJointConfig(ScriptConfig):
    """runs/scripts/training/train_policy_joint.py: a J-bound policy and the flow's guidance trained together."""

    flow_ckpt: Path  # trained flow (prior + guidance); its guidance is trained further, the prior stays frozen
    # adaptive: the policy of init_policy (train_policy.py on that flow, own_encoder), trained further; static: a
    # non-adaptive policy (StaticPolicy: one learned raw design per experiment, the same for every rollout), new
    policy_type: Literal["adaptive", "static"]
    init_policy: Path | None  # adaptive only; null for static
    static_init_std: float | None  # static only: std of the initial raw designs (normal around 0); null for adaptive
    out: str  # prefix of <out>_flow.pt and <out>_policy.pt
    log_csv: Path | None  # one row per step; or null
    prior_field: Literal["learned", "gaussian"]  # J-bound: learned | gaussian
    n_tau: int  # flow times of the policy's J-bound per step (each shared by the batch)
    no_weighting: bool  # policy: the unweighted FM loss ||r - w||^2 instead of -J (no omega_tau; JADAI-style; no
    # bound). Evaluation stays weighted
    # final: the policy's loss scores h_{1:Q}; sum_fixed: the sum over every prefix h_{1:t}, t = 1..Q (as
    # train_policy.py; JADAI's fixed-length objective). Evaluation stays on h_{1:Q}
    policy_term: Literal["final", "sum_fixed"]
    Q: int  # readings per rollout
    # the guidance's loss on the policy's histories (every prefix, designs detached) is averaged with random_mix x its
    # loss on random designs of a random length; 0 = the policy's histories only
    random_mix: float
    epochs: int
    steps_per_epoch: int
    batch: int
    lr_policy: float  # one-cycle maximum
    lr_guidance: float
    ckpt_every: int
    # periodic evaluation on fixed validation rollouts with the current guidance (flow_bed.pipeline.policy_eval)
    eval_every: int | None  # epochs; null = never
    eval_batch: int
    eval_metrics: list[str]  # of j_bound, eig_j, eig_div
    eval_n_tau: int
    divergence: Literal["exact", "hutchinson"]  # eig_div
    eval_csv: Path | None
    seed: int
    device: str
