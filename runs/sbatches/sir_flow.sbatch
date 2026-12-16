#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=sir_flow
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# SIR, stage 2: history encoder + guidance (the posterior) on the prior of sir_prior.sbatch. Submit from the
# repository root:
#   RUN=tc_b256_k32 FLOW_ARGS="--loss-weight t_over_c_expanded --batch 256 --flow-times 32" \
#       sbatch runs/sbatches/sir_flow.sbatch
# The settings not given in FLOW_ARGS are those of runs/configs/sir/flow.yaml.
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

RUN=${RUN:-sir_flow}           # checkpoint: checkpoints/sir_runs/$RUN/flow.pt
PRIOR=${PRIOR:-prior}          # the prior is checkpoints/sir_runs/prior/$PRIOR.pt
FLOW_ARGS=${FLOW_ARGS:-}       # extra arguments, e.g. --loss-weight t_over_c_expanded --flow-times 32

OUT=checkpoints/sir_runs/$RUN
mkdir -p $OUT

python -u runs/scripts/training/train_sir_flow.py --config runs/configs/sir/flow.yaml \
    --prior-from checkpoints/sir_runs/prior/$PRIOR.pt $FLOW_ARGS --out $OUT/flow.pt
