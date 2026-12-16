#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=sir_policy_weights
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# SIR, stage 3: three policies on one GPU, the three weights of the matching utility (1/b_t, t^2, none) with
# otherwise the same settings, each as in sir_policy.sbatch. Submit from the repository root:
#   RUN=tc_b256_k32 PREFIX=final SUFFIX=lr1e-3_h05_e50 CONFIG=policy_finalq \
#       POLICY_ARGS="--utility matching --flow-times 32 --lr 1e-3 --dy-window 0.5 --epochs 50" \
#       sbatch runs/sbatches/sir_policy_weights.sbatch
# trains ${PREFIX}_invb_$SUFFIX, ${PREFIX}_t2_$SUFFIX and ${PREFIX}_none_$SUFFIX. Each training writes its own log to
# checkpoints/sir_runs/$RUN/train_<name>.log and its loss of every step to <name>.csv; the job ends when all three
# have ended and fails if any of them failed.

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

RUN=${RUN:-sir_flow}           # the flow is checkpoints/sir_runs/$RUN/flow.pt
PREFIX=${PREFIX:-policy}       # the policies are ${PREFIX}_<invb|t2|none>_$SUFFIX
SUFFIX=${SUFFIX:-run}
CONFIG=${CONFIG:-policy_finalq}
POLICY_ARGS=${POLICY_ARGS:-}   # the settings shared by the three, without --match-weight

OUT=checkpoints/sir_runs/$RUN

one() {  # WEIGHT NAME
  local P=${PREFIX}_$2_$SUFFIX
  python -u runs/scripts/training/train_sir_policy.py --config runs/configs/sir/$CONFIG.yaml \
      --flow-ckpt $OUT/flow.pt $POLICY_ARGS --match-weight $1 --out $OUT/$P.pt --log-csv $OUT/$P.csv \
      > $OUT/train_$P.log 2>&1
}

one inv_b invb & A=$!
one t_squared t2 & B=$!
one none none & C=$!
SA=0; SB=0; SC=0
wait $A || SA=$?
wait $B || SB=$?
wait $C || SC=$?
echo "$RUN ${PREFIX}_*_$SUFFIX: invb exit $SA   t2 exit $SB   none exit $SC"
[ $SA -eq 0 ] && [ $SB -eq 0 ] && [ $SC -eq 0 ]
