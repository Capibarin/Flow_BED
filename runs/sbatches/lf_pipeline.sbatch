#!/bin/bash
#SBATCH --job-name=lf_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
# Location finding: prior -> encoder + guidance -> policy. Submit from the repository root (mkdir -p logs first):
#   sbatch runs/sbatches/lf_pipeline.sbatch
#   RUN=sigma1 FLOW_SET="{sigma: 1.0}" POLICY=detach POLICY_SET="{detach_policy_input: true}" \
#       sbatch runs/sbatches/lf_pipeline.sbatch
set -e

RUN=${RUN:-lf_attn}            # checkpoints go to checkpoints/runs/$RUN
FLOW_SET=${FLOW_SET:-}         # changed keys of flow_attn.yaml (YAML mapping), e.g. "{sigma: 1.0, m: 1.0e-3}"
POLICY=${POLICY:-policy}       # name of the policy checkpoint
POLICY_SET=${POLICY_SET:-}     # changed keys of policy_div.yaml, e.g. "{detach_policy_input: true, seed: 43}"

OUT=checkpoints/runs/$RUN
mkdir -p $OUT

# each stage's config is written to $OUT next to its checkpoint
python runs/sbatches/make_config.py runs/configs/lf/prior.yaml $OUT/prior.yaml "{out: $OUT/prior.pt}"
python runs/scripts/training/train_flow.py --config $OUT/prior.yaml
python runs/sbatches/make_config.py runs/configs/lf/flow_attn.yaml $OUT/guidance.yaml \
    "{init_prior: $OUT/prior.pt, out: $OUT/guidance.pt}" "$FLOW_SET"
python runs/scripts/training/train_flow.py --config $OUT/guidance.yaml
python runs/sbatches/make_config.py runs/configs/lf/policy_div.yaml $OUT/$POLICY.yaml \
    "{flow_ckpt: $OUT/guidance.pt, out: $OUT/$POLICY.pt, log_csv: $OUT/$POLICY.csv}" "$POLICY_SET"
python runs/scripts/training/train_lf_policy.py --config $OUT/$POLICY.yaml
