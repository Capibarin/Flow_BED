#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=hh_prior
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Hodgkin-Huxley, stage 1: the prior flow (independent of the current range, shared by every posterior).
# Submit from the repository root:  sbatch runs/sbatches/hh_prior.sbatch
#   PRIOR_ARGS="--seed 2" PRIOR=prior_s2 sbatch runs/sbatches/hh_prior.sbatch
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

PRIOR=${PRIOR:-prior}          # checkpoint: checkpoints/hh_runs/prior/$PRIOR.pt
PRIOR_ARGS=${PRIOR_ARGS:-}     # extra arguments, e.g. --seed 2

python -u runs/scripts/training/train_hh_prior.py --config runs/configs/hh/prior.yaml $PRIOR_ARGS \
    --out checkpoints/hh_runs/prior/$PRIOR.pt
