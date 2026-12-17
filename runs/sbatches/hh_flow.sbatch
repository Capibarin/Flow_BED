#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=hh_flow
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Hodgkin-Huxley, stage 2: history encoder + guidance (the posterior) for the current range [0, HI], on the data of
# hh_data.sbatch and the prior of hh_prior.sbatch. Submit from the repository root:
#   HI=10 RUN=tc_b256_k32 FLOW_ARGS="--loss-weight t_over_c_expanded --batch 256 --flow-times 32" \
#       sbatch runs/sbatches/hh_flow.sbatch
# The settings not given in FLOW_ARGS are those of runs/configs/hh/flow.yaml.
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

HI=${HI:?upper limit of the current range, e.g. 10}
RUN=${RUN:-tc_b256_k32}        # checkpoint: checkpoints/hh_runs/r$HI/$RUN/flow.pt
PRIOR=${PRIOR:-prior}          # the prior is checkpoints/hh_runs/prior/$PRIOR.pt
FLOW_ARGS=${FLOW_ARGS:-}       # extra arguments, e.g. --flow-times 8

OUT=checkpoints/hh_runs/r$HI/$RUN
mkdir -p $OUT

python -u runs/scripts/training/train_hh_flow.py --config runs/configs/hh/flow.yaml \
    --data checkpoints/hh_runs/r$HI/data --prior-from checkpoints/hh_runs/prior/$PRIOR.pt $FLOW_ARGS \
    --out $OUT/flow.pt
