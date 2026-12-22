#!/bin/bash
# More seeds of four policies on the guidance checkpoints/lf_runs/tc_b256_k32 (batch 256, 32 flow times), which must
# exist, all with --detach-policy-input, the matching utility, the guidance's batch size and 32 flow times, --lr 1e-3:
#   final30_<w>_lr1e-3_s<seed>, final10_<w>_lr1e-3_s<seed>              the final term, q = 30 or q = 10
#   sum30_detach_<w>_lr1e-3_s<seed>, sum10_detach_<w>_lr1e-3_s<seed>    the sum with a fixed number of steps, q = 30
#                                                                      or q = 10 for every batch
# with <w> = invb (1/b_t), t2 (t^2), none (unweighted; WEIGHTS="inv_b" leaves out the others) and the seeds 44 and 45
# (SEEDS sets others): 24 policies, next to seed 43 in tc_b256_k32 (final30_<w>_lr1e-3, final10_<w>_lr1e-3) and
# tc_b256_k32_set2 (sum30_detach_<w>_lr1e-3, sum10_detach_<w>_lr1e-3). They are saved to a new folder,
# checkpoints/lf_runs/tc_b256_k32_seeds, which holds a link to the guidance of tc_b256_k32.
# The two final policies of a seed share one GPU, and so do the 10-step sums of two seeds (lf_policy_pair.sbatch; an
# odd one runs alone); the 30-step sums run alone and are submitted last: 15 jobs. Training only, to be evaluated
# afterwards. LR sets another peak.
# From the repository root:  bash runs/sbatches/lf_grid_seeds.sh
set -e

B=256
K=32
LR=${LR:-1e-3}
SEEDS=${SEEDS:-"44 45"}
WEIGHTS=${WEIGHTS:-"inv_b t_squared none"}
SRC=tc_b${B}_k$K
RUN=${SRC}_seeds
POLICY_COMMON="--utility matching --flow-times $K --detach-policy-input --lr $LR --batch $B"

tag() {  # name of a weight in the policy names
  case $1 in
    inv_b) echo invb ;;
    t_squared) echo t2 ;;
    none) echo none ;;
    *) echo "unknown weight $1" >&2; exit 1 ;;
  esac
}

mkdir -p logs
test -f checkpoints/lf_runs/$SRC/guidance.pt || { echo "checkpoints/lf_runs/$SRC/guidance.pt is missing"; exit 1; }
for w in $WEIGHTS; do tag $w > /dev/null; done
mkdir -p checkpoints/lf_runs/$RUN  # the new folder, with the guidance of tc_b256_k32
ln -sfn ../$SRC/guidance.pt checkpoints/lf_runs/$RUN/guidance.pt

for w in $WEIGHTS; do
  T=$(tag $w)
  for s in $SEEDS; do
    ARGS="$POLICY_COMMON --seed $s --q-min 2 --match-weight $w --policy-term final"
    RUN_A=$RUN POLICY_A=final30_${T}_lr${LR}_s$s POLICY_ARGS_A="$ARGS --Q 30" \
    RUN_B=$RUN POLICY_B=final10_${T}_lr${LR}_s$s POLICY_ARGS_B="$ARGS --Q 10" \
      sbatch --job-name=lf_final_${T}_s$s runs/sbatches/lf_policy_pair.sbatch
  done
done
for w in $WEIGHTS; do  # the 10-step sums, two seeds per GPU
  T=$(tag $w)
  ARGS="$POLICY_COMMON --q-min 10 --Q 10 --match-weight $w --policy-term sum"
  set -- $SEEDS
  while [ $# -gt 0 ]; do
    if [ $# -ge 2 ]; then
      RUN_A=$RUN POLICY_A=sum10_detach_${T}_lr${LR}_s$1 POLICY_ARGS_A="$ARGS --seed $1" \
      RUN_B=$RUN POLICY_B=sum10_detach_${T}_lr${LR}_s$2 POLICY_ARGS_B="$ARGS --seed $2" \
        sbatch --job-name=lf_sum10_${T}_s$1_s$2 runs/sbatches/lf_policy_pair.sbatch
      shift 2
    else
      RUN=$RUN POLICY=sum10_detach_${T}_lr${LR}_s$1 POLICY_ARGS="$ARGS --seed $1" \
        sbatch --job-name=lf_sum10_${T}_s$1 runs/sbatches/lf_policy.sbatch
      shift
    fi
  done
done
for w in $WEIGHTS; do
  T=$(tag $w)
  for s in $SEEDS; do
    RUN=$RUN POLICY=sum30_detach_${T}_lr${LR}_s$s \
    POLICY_ARGS="$POLICY_COMMON --seed $s --q-min 30 --Q 30 --match-weight $w --policy-term sum" \
      sbatch --job-name=lf_sum30_${T}_s$s runs/sbatches/lf_policy.sbatch
  done
done
