#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=sir_policy
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# SIR, stage 3: a policy on the frozen flow of sir_flow.sbatch. Submit from the repository root:
#   RUN=tc_b256_k32 POLICY=final_invb_lr1e-3 CONFIG=policy_finalq \
#       POLICY_ARGS="--utility matching --match-weight inv_b --flow-times 32 --lr 1e-3" sbatch runs/sbatches/sir_policy.sbatch
# CONFIG is a file of runs/configs/sir (policy_finalq: final term on the full history; policy_sumdetach: sum over the
# steps with the policy input detached); the settings not given in POLICY_ARGS are its settings.
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

RUN=${RUN:-sir_flow}           # the flow is checkpoints/sir_runs/$RUN/flow.pt
POLICY=${POLICY:-policy}       # name of the policy checkpoint
CONFIG=${CONFIG:-policy_finalq}
POLICY_ARGS=${POLICY_ARGS:-}   # extra arguments, e.g. --utility matching --flow-times 32 --lr 1e-3

OUT=checkpoints/sir_runs/$RUN

python -u runs/scripts/training/train_sir_policy.py --config runs/configs/sir/$CONFIG.yaml --flow-ckpt $OUT/flow.pt \
    $POLICY_ARGS --out $OUT/$POLICY.pt --log-csv $OUT/$POLICY.csv
