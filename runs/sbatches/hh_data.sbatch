#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=hh_data
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Hodgkin-Huxley, stage 0: the simulated sweeps of one current range [0, HI] uA/cm^2 (500,000 training and 20,000
# held-out cells with 16 random-current sweeps each), in checkpoints/hh_runs/r$HI/data. A split that exists is kept.
# Submit from the repository root (mkdir -p logs first):  HI=10 sbatch runs/sbatches/hh_data.sbatch
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

HI=${HI:?upper limit of the current range, e.g. 10}

OUT=checkpoints/hh_runs/r$HI/data

[ -f $OUT/train_y.pt ] || python -u runs/scripts/training/make_hh_data.py --out $OUT --current-range 0 $HI \
    --split train --cells 500000 --seed 100
[ -f $OUT/test_y.pt ] || python -u runs/scripts/training/make_hh_data.py --out $OUT --current-range 0 $HI \
    --split test --cells 20000 --seed 200
