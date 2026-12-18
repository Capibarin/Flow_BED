#!/bin/bash
# Policies with a ten times larger learning rate (--lr 1e-3: the peak of the one-cycle schedule,
# instead of the 1e-4 of runs/configs/lf/policy_div.yaml) for the three weights of the matching utility: 1/b_t
# (inv_b), t^2 (t_squared) and unweighted (none), on the two guidances
# checkpoints/lf_runs/tc_b<batch>_k32 (1/b_t loss in its expanded form, 32 flow times per history, batch 256 or 1024,
# no antithetic pairs), which must exist. On each, 3 weights x 3 policy terms (detached sum, final30, final10)
# = 9 policies, trained with the guidance's batch size and 32 flow times = 18 policies: final30_<w>_lr1e-3,
# final10_<w>_lr1e-3, sum_detach_<w>_lr1e-3 with <w> = invb, t2, none, next to the same policies at 1e-4
# (final30_invb, final30_t2, ...) of the earlier grids. WEIGHTS="t_squared none" leaves out the 1/b_t policies if
# they are already trained.
# The two final policies of a guidance and a weight share one GPU (lf_policy_pair.sbatch); the detached sums run
# alone and are submitted last: 12 jobs. SUM_TIME sets their time limit (default: that of lf_policy.sbatch), e.g.
# SUM_TIME=72:00:00. LR sets another peak, e.g. LR=3e-4. Training only, to be evaluated afterwards. Seed 43.
# From the repository root:  bash runs/sbatches/lf_grid_lr_weights.sh
set -e

BATCHES="256 1024"
K=32
LR=${LR:-1e-3}
WEIGHTS=${WEIGHTS:-"inv_b t_squared none"}
POLICY_COMMON="--utility matching --flow-times $K --q-min 2 --detach-policy-input --seed 43 --lr $LR"

tag() {  # name of a weight in the policy names
  case $1 in
    inv_b) echo invb ;;
    t_squared) echo t2 ;;
    none) echo none ;;
    *) echo "unknown weight $1" >&2; exit 1 ;;
  esac
}

mkdir -p logs
for b in $BATCHES; do
  test -f checkpoints/lf_runs/tc_b${b}_k$K/guidance.pt || { echo "checkpoints/lf_runs/tc_b${b}_k$K/guidance.pt is missing"; exit 1; }
done
for w in $WEIGHTS; do tag $w > /dev/null; done
for b in $BATCHES; do
  RUN=tc_b${b}_k$K
  for w in $WEIGHTS; do
    T=$(tag $w)
    ARGS="$POLICY_COMMON --match-weight $w --batch $b --policy-term final"
    RUN_A=$RUN POLICY_A=final30_${T}_lr$LR POLICY_ARGS_A="$ARGS --Q 30" \
    RUN_B=$RUN POLICY_B=final10_${T}_lr$LR POLICY_ARGS_B="$ARGS --Q 10" \
      sbatch --job-name=lf_final_${T}_lr${LR}_b$b runs/sbatches/lf_policy_pair.sbatch
  done
done
for b in $BATCHES; do
  RUN=tc_b${b}_k$K
  for w in $WEIGHTS; do
    T=$(tag $w)
    RUN=$RUN POLICY=sum_detach_${T}_lr$LR \
    POLICY_ARGS="$POLICY_COMMON --match-weight $w --batch $b --policy-term sum --Q 30" \
      sbatch ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_${T}_lr${LR}_b$b runs/sbatches/lf_policy.sbatch
  done
done
