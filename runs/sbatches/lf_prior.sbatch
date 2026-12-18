#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=lf_prior
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Location finding, stage 1: the prior flow (theta ~ N(0, I), so one prior serves every sigma and m).
# Submit from the repository root (mkdir -p logs first):  sbatch runs/sbatches/lf_prior.sbatch
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

OUT=checkpoints/lf_runs/prior
mkdir -p $OUT

python runs/scripts/training/train_lf_flow.py --config runs/configs/lf/prior.yaml --out $OUT/prior.pt
