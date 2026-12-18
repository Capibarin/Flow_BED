#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=lf_policy
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Location finding, stage 3: a policy on the frozen guidance of lf_guidance.sbatch. Submit from the repository root:
#   RUN=sigma1 POLICY=detach POLICY_ARGS="--detach-policy-input" sbatch runs/sbatches/lf_policy.sbatch
#   RUN=t2_e400 POLICY=sum_detach_invb POLICY_ARGS="--utility matching --flow-times 8 --detach-policy-input" \
#       sbatch runs/sbatches/lf_policy.sbatch
# The settings not given in POLICY_ARGS are those of runs/configs/lf/policy_div.yaml.
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

RUN=${RUN:-lf_attn}            # the guidance is checkpoints/lf_runs/$RUN/guidance.pt
POLICY=${POLICY:-policy}       # name of the policy checkpoint
POLICY_ARGS=${POLICY_ARGS:-}   # extra arguments, e.g. --detach-policy-input --seed 43

OUT=checkpoints/lf_runs/$RUN

python runs/scripts/training/train_lf_policy.py --config runs/configs/lf/policy_div.yaml --flow-ckpt $OUT/guidance.pt \
    $POLICY_ARGS --out $OUT/$POLICY.pt --log-csv $OUT/$POLICY.csv
