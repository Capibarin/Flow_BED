#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=lf_guidance
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Location finding, stage 2: encoder + guidance on the shared prior of lf_prior.sbatch. Submit from the repository root:
#   RUN=sigma1 FLOW_ARGS="--sigma 1.0" sbatch runs/sbatches/lf_guidance.sbatch
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

RUN=${RUN:-lf_attn}            # checkpoints go to checkpoints/lf_runs/$RUN
FLOW_ARGS=${FLOW_ARGS:-}       # extra arguments, e.g. --sigma 1.0 --m 1e-3

OUT=checkpoints/lf_runs/$RUN
mkdir -p $OUT

python runs/scripts/training/train_lf_flow.py --config runs/configs/lf/flow_attn.yaml \
    --init-prior checkpoints/lf_runs/prior/prior.pt $FLOW_ARGS --out $OUT/guidance.pt
