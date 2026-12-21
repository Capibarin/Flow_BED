#!/bin/bash
# Two variants of the policies trained before (final and detached sum with q ~ U{2, ..., 30}, both with
# --detach-policy-input, in checkpoints/lf_runs/tc_b<batch>_k32), for the three weights of the matching utility: 1/b_t
# (inv_b), t^2 (t_squared) and unweighted (none), on the two guidances checkpoints/lf_runs/tc_b<batch>_k32, which
# must exist:
#   final30_nodetach_<w>, final10_nodetach_<w>   the final term without --detach-policy-input: a design is also
#                                                trained through the later designs that the policy chooses from it
#   sum30_detach_<w>, sum10_detach_<w>           the detached sum with a fixed number of steps, q = 30 or q = 10 for
#                                                every batch (--q-min 30 --Q 30, --q-min 10 --Q 10), instead of
#                                                q ~ U{2, ..., 30}
# with <w> = invb, t2, none: 12 policies per guidance = 24 policies, trained with the guidance's batch size, 32 flow
# times and --lr 1e-3 (LR sets another peak). They are saved to new folders, checkpoints/lf_runs/tc_b<batch>_k32_set2,
# which hold a link to the guidance of tc_b<batch>_k32.
# The two final policies of a guidance and a weight share one GPU (lf_policy_pair.sbatch); the sums run alone and are
# submitted last: 18 jobs. A sum with q = 30 for every batch costs about twice the sum with a random q, which took
# up to 23 h with batch 1024: SUM_TIME sets the time limit of the sums with q = 30 (default: that of
# lf_policy.sbatch), e.g. SUM_TIME=48:00:00. WEIGHTS="t_squared none" leaves out a weight. Training only, to be
# evaluated afterwards. Seed 43.
# From the repository root:  bash runs/sbatches/lf_grid_nodetach_fixed_sum.sh
set -e

BATCHES="256 1024"
K=32
LR=${LR:-1e-3}
WEIGHTS=${WEIGHTS:-"inv_b t_squared none"}
POLICY_COMMON="--utility matching --flow-times $K --seed 43 --lr $LR"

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
for b in $BATCHES; do  # the new folders, with the guidance of tc_b<batch>_k32
  mkdir -p checkpoints/lf_runs/tc_b${b}_k${K}_set2
  ln -sfn ../tc_b${b}_k$K/guidance.pt checkpoints/lf_runs/tc_b${b}_k${K}_set2/guidance.pt
done
for b in $BATCHES; do
  RUN=tc_b${b}_k${K}_set2
  for w in $WEIGHTS; do
    T=$(tag $w)
    ARGS="$POLICY_COMMON --q-min 2 --match-weight $w --batch $b --policy-term final"
    RUN_A=$RUN POLICY_A=final30_nodetach_${T}_lr$LR POLICY_ARGS_A="$ARGS --Q 30" \
    RUN_B=$RUN POLICY_B=final10_nodetach_${T}_lr$LR POLICY_ARGS_B="$ARGS --Q 10" \
      sbatch --job-name=lf_final_nodetach_${T}_b$b runs/sbatches/lf_policy_pair.sbatch
  done
done
for b in $BATCHES; do
  RUN=tc_b${b}_k${K}_set2
  for w in $WEIGHTS; do
    T=$(tag $w)
    ARGS="$POLICY_COMMON --detach-policy-input --match-weight $w --batch $b --policy-term sum"
    RUN=$RUN POLICY=sum10_detach_${T}_lr$LR POLICY_ARGS="$ARGS --q-min 10 --Q 10" \
      sbatch --job-name=lf_sum10_${T}_b$b runs/sbatches/lf_policy.sbatch
    RUN=$RUN POLICY=sum30_detach_${T}_lr$LR POLICY_ARGS="$ARGS --q-min 30 --Q 30" \
      sbatch ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum30_${T}_b$b runs/sbatches/lf_policy.sbatch
  done
done
