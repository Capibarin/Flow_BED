# Flow_BED

Flow matching with learned likelihood guidance for Bayesian experimental design.

```
src/flow_bed/
  config.py              YAML configs for the training scripts (--config, the only argument)
  models/                PriorFlowModel, LikelihoodGuidanceModel, history encoders, Policy, PosteriorSampler
  simulators/            linear_gaussian.py (toy problem with analytic posterior), location_finding.py
  pipeline/              builders.py (simulator, flow and policy from checkpoint configs), training.py, latent.py,
                         policy_loss.py, pde_policy.py, rollouts.py, true_posterior.py
runs/
  configs/lf/            prior.yaml, flow_attn.yaml (encoder + guidance), policy_div.yaml, joint_div.yaml
  sbatches/              lf_pipeline.sbatch: prior -> guidance -> policy on one GPU (SLURM)
  scripts/
    training/            train_flow.py, train_lf_policy.py, train_lf_joint.py, train_toy.py
    evaluation/          eval_lf_spce.py, eval_lf_eig_per_step.py, eval_lf_posterior.py, eval_toy_nobs.py
    figures/             lf_rollout_figures.py, lf_true_posterior_figures.py, sample_toy.py
tests/
```

## Setup

```bash
uv venv && source .venv/bin/activate      # or python -m venv .venv
uv pip install -e .                       # or pip install -e .; ".[dev]" adds pytest and ruff
pytest
python runs/scripts/training/train_toy.py --config runs/configs/toy/toy.yaml && python runs/scripts/figures/sample_toy.py
```

`pip install -e .` installs everything the scripts need. Plain pip pulls the default CUDA build of torch; if the
machine's driver is older, install torch for its CUDA version first (e.g. `pip install torch --index-url
https://download.pytorch.org/whl/cu126`).

## Idea

Linear path `theta_t = t theta_1 + (1 - t) theta_0`, `theta_0 ~ N(0, I)`. For this path the score and the
velocity are related by `v_t(x) = x / t + c(t) s_t(x)` with `c(t) = sigma_t / t`, so Bayes' rule in score
space becomes

```
v_t(x | y, eps) = v_prior(x, t) + c(t) * grad_x log p_t(y | x, eps)
```

`PriorFlowModel` learns `v_prior`; `LikelihoodGuidanceModel` learns the correction `g ≈ grad_x log p_t(y | x, eps)`
by regressing `v_prior + c(t) g` onto the conditional flow-matching target on joint simulator samples
`(theta, eps, y)`. For several observations the term factorises, `sum_i g(x, t, y_i, eps_i)`, which the model
does internally (with an optional mask for variable numbers of observations).

`PosteriorSampler` integrates the guided field with torchdyn (`sample`, 0 → 1) and evaluates
`log q(theta | y, eps)` by integrating the reversed field with the divergence term (`log_prob`, 1 → 0),
using either the exact trace or a Hutchinson estimator.

## Location finding

Three training scripts, each configured by a YAML file in `runs/configs/lf/`. `--config` is required and is the only
argument: the file holds every setting (paths included), the scripts have no defaults, and missing or unknown keys
are errors. Each script's settings and their types are a pydantic model in `src/flow_bed/schemas.py`. For a variant, copy the config and change it. The configs reproduce the current runs: the 400k-step
attention posterior, the decoupled divergence policy and the joint policy + posterior training.

The outcome model `y ~ N(log(b + sum_k a / (m + |xi - theta_k|^2)), sigma^2)` is set when the flow is trained
(`sigma`, `m` in `flow_attn.yaml`) and stored in its checkpoint; the policy, evaluation and figure
scripts take it from the flow checkpoint. Checkpoints without these keys use the defaults (0.5, 1e-4). Scripts that
can run on random designs alone (`eval_lf_spce.py`, `eval_lf_eig_per_step.py`, `lf_true_posterior_figures.py`)
take `--sigma` and `--m` for that case; next to a flow, a value that differs from the flow's is an error.

```bash
# 1) posterior flow on random designs, from scratch: prior (50 x 1000 steps), then encoder + guidance (400 x 1000 steps)
python runs/scripts/training/train_flow.py --config runs/configs/lf/flow_attn.yaml
#    or with the frozen prior of an existing flow checkpoint (encoder + guidance only, ~3 h): set init_prior; with
#    checkpoints/train_curve_anneal_silu/ckpts/prior_silu.pt this reproduces .../s1_400k_attn.pt

# 2a) decoupled: policy on the frozen flow (flow_ckpt), 400 x 781 steps (~2 days)
python runs/scripts/training/train_lf_policy.py --config runs/configs/lf/policy_div.yaml

# 2b) or joint: policy and posterior (encoder + guidance) together, starting from the flow (init_flow), 400 x 781
#     steps (~2 days); writes <out>_flow.pt and <out>_policy.pt
python runs/scripts/training/train_lf_joint.py --config runs/configs/lf/joint_div.yaml

# 3) evaluation: sPCE (T = 30) and the Figure 5 rollouts (joint: the flow is <out>_flow.pt, the policy <out>_policy.pt)
python runs/scripts/evaluation/eval_lf_spce.py --flow-ckpt checkpoints/lf_flow_attn.pt \
    --policy finalrandq=checkpoints/lf_policy_div_finalrandq.pt
python runs/scripts/figures/lf_rollout_figures.py --flow-ckpt checkpoints/lf_flow_attn.pt \
    --policy finalrandq=checkpoints/lf_policy_div_finalrandq.pt --out checkpoints/figures_v2
```

`init_prior` can point to any flow checkpoint (or a prior-only one with "config" and "prior"). Check `out` before a
run: it may hold an older checkpoint. `ckpt_every: n` saves the current model to `out` every n epochs.

The policy is trained on the final history of each rollout of Q experiments (-EIG of the whole rollout). Variant:
`detach_policy_input: true` in `policy_div.yaml` (no gradient through the history the policy sees). `n_tau` sets how many flow
times the divergence loss averages over per step (one rollout, scored at each).

### On a SLURM cluster

`runs/sbatches/lf_pipeline.sbatch` trains the prior (`prior.yaml`), then encoder + guidance on it (`flow_attn.yaml`),
then a policy (`policy_div.yaml`) into `checkpoints/runs/$RUN`; `runs/sbatches/lf_eval.sbatch` evaluates a policy
(sPCE and Figures 2 and 5). Settings are environment variables, see the top of each file; `FLOW_SET` and
`POLICY_SET` are YAML mappings of changed config keys. Each stage's config is written next to its checkpoint by
`runs/sbatches/make_config.py` (base config + run paths + those changes), so every run keeps its exact settings.

```bash
mkdir -p logs
RUN=sigma1 FLOW_SET="{sigma: 1.0}" POLICY=detach POLICY_SET="{detach_policy_input: true}" \
    sbatch runs/sbatches/lf_pipeline.sbatch
RUN=sigma1 POLICY=detach sbatch --dependency=afterok:<training job id> runs/sbatches/lf_eval.sbatch
```

For a grid, `lf_prior.sbatch`, `lf_guidance.sbatch` and `lf_policy.sbatch` run the three stages as separate jobs (one
prior for all, since it does not depend on sigma and m). `runs/sbatches/lf_grid.sh` submits a whole grid at once with
dependencies (prior -> a guidance per simulator -> its policies -> their evaluations); edit the lists at its top.

```bash
bash runs/sbatches/lf_grid.sh
```
