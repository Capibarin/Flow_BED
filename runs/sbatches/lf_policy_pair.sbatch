#!/bin/bash
#SBATCH --output=/home/icb/egor.antipov/Flow_BED/logs/%x_%j.out
#SBATCH --job-name=lf_policy_pair
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --constraint="a100_80gb|h100_80gb"
#SBATCH --output=logs/%x_%j.out
# Location finding, stage 3: two policies on one GPU, each as in lf_policy.sbatch (for trainings that leave most of
# the GPU unused). Submit from the repository root:
#   RUN_A=tc_b256_k32 POLICY_A=final10_invb POLICY_ARGS_A="--utility matching --flow-times 32 --match-weight inv_b ..." \
#   RUN_B=tc_b256_k32 POLICY_B=final10_none POLICY_ARGS_B="--utility matching --flow-times 32 --match-weight none ..." \
#       sbatch runs/sbatches/lf_policy_pair.sbatch
# The settings not given in POLICY_ARGS_A / _B are those of runs/configs/lf/policy_div.yaml. Each training writes its
# own log to checkpoints/lf_runs/$RUN/train_$POLICY.log; the job ends when both have ended and fails if either failed.
# Pair trainings of similar length: the GPU is held until the slower one is done.

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate flow-bed
cd $HOME/Flow_BED

one() {  # RUN POLICY POLICY_ARGS
  local OUT=checkpoints/lf_runs/$1
  python -u runs/scripts/training/train_lf_policy.py --config runs/configs/lf/policy_div.yaml \
      --flow-ckpt $OUT/guidance.pt $3 --out $OUT/$2.pt --log-csv $OUT/$2.csv > $OUT/train_$2.log 2>&1
}

one "$RUN_A" "$POLICY_A" "$POLICY_ARGS_A" & A=$!
one "$RUN_B" "$POLICY_B" "$POLICY_ARGS_B" & B=$!
SA=0; SB=0
wait $A || SA=$?
wait $B || SB=$?
echo "$RUN_A/$POLICY_A: exit $SA   $RUN_B/$POLICY_B: exit $SB"
[ $SA -eq 0 ] && [ $SB -eq 0 ]
