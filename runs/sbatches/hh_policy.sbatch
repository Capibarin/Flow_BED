#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=hh_policy
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Hodgkin-Huxley, stage 3: three policies on the frozen flow of hh_flow.sbatch, the three weights of the matching
# utility (1/b_t, t^2, none) with otherwise the same settings, trained in one process on the same cells and noise
# (they share every simulator call, which is the cost of a step). Submit from the repository root:
#   HI=10 RUN=tc_b256_k32 PREFIX=final SUFFIX=lr1e-3_h10_q5 CONFIG=policy_final \
#       POLICY_ARGS="--fd-step 1.0 --lr 1e-3 --sweeps 5" sbatch runs/sbatches/hh_policy.sbatch
# trains ${PREFIX}_invb_$SUFFIX, ${PREFIX}_t2_$SUFFIX and ${PREFIX}_none_$SUFFIX in checkpoints/hh_runs/r$HI/$RUN;
# each writes <name>.pt, <name>.csv (loss of every step) and <name>_val.csv (our bound on held-out cells).
# CONFIG is a file of runs/configs/hh (policy_final: final term on the full history; policy_sumdetach: sum over the
# sweeps); the settings not given in POLICY_ARGS are its settings. A job that ran into the time limit is continued by
# submitting it again with --resume added to POLICY_ARGS.
set -e

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

HI=${HI:?upper limit of the current range, e.g. 10}
RUN=${RUN:-tc_b256_k32}        # the flow is checkpoints/hh_runs/r$HI/$RUN/flow.pt
PREFIX=${PREFIX:-policy}       # the policies are ${PREFIX}_<invb|t2|none>_$SUFFIX
SUFFIX=${SUFFIX:-run}
CONFIG=${CONFIG:-policy_final}
POLICY_ARGS=${POLICY_ARGS:-}   # the settings shared by the three, e.g. --fd-step 1.0 --lr 1e-3 --sweeps 5

OUT=checkpoints/hh_runs/r$HI/$RUN

python -u runs/scripts/training/train_hh_policy.py --config runs/configs/hh/$CONFIG.yaml --flow-ckpt $OUT/flow.pt \
    $POLICY_ARGS --match-weight inv_b t_squared none --out "$OUT/${PREFIX}_{weight}_$SUFFIX.pt"
