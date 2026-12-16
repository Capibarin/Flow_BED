#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=sir_prior
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# SIR, stage 1: the prior flow on the filtered prior of z (shared by every posterior of a grid).
# Submit from the repository root (mkdir -p logs first):  sbatch runs/sbatches/sir_prior.sbatch
#   PRIOR_ARGS="--seed 2" PRIOR=prior_s2 sbatch runs/sbatches/sir_prior.sbatch
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

PRIOR=${PRIOR:-prior}          # checkpoint: checkpoints/sir_runs/prior/$PRIOR.pt
PRIOR_ARGS=${PRIOR_ARGS:-}     # extra arguments, e.g. --seed 2

OUT=checkpoints/sir_runs/prior
mkdir -p $OUT

python -u runs/scripts/training/train_sir_flow.py --config runs/configs/sir/flow.yaml --prior-only $PRIOR_ARGS \
    --out $OUT/$PRIOR.pt
