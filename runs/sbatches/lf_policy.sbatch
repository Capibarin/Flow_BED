#!/bin/bash
#SBATCH --job-name=lf_policy
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
# Location finding, stage 3: a policy on the frozen guidance of lf_guidance.sbatch. Submit from the repository root:
#   RUN=sigma1 POLICY=detach POLICY_SET="{detach_policy_input: true}" sbatch runs/sbatches/lf_policy.sbatch
set -e

RUN=${RUN:-lf_attn}            # the guidance is checkpoints/runs/$RUN/guidance.pt
POLICY=${POLICY:-policy}       # name of the policy checkpoint
POLICY_SET=${POLICY_SET:-}     # changed keys of policy_div.yaml (YAML mapping), e.g. "{detach_policy_input: true, seed: 43}"

OUT=checkpoints/runs/$RUN

python runs/sbatches/make_config.py runs/configs/lf/policy_div.yaml $OUT/$POLICY.yaml \
    "{flow_ckpt: $OUT/guidance.pt, out: $OUT/$POLICY.pt, log_csv: $OUT/$POLICY.csv}" "$POLICY_SET"
python runs/scripts/training/train_lf_policy.py --config $OUT/$POLICY.yaml
