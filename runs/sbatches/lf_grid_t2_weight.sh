#!/bin/bash
# Policies with the t^2 weight of the matching utility (--match-weight t_squared) on the two guidances of
# lf_grid_flow_times.sh (checkpoints/runs/tc_b<batch>_k32: 1/b_t loss in its expanded form, 32 flow times per history,
# batch 256 or 1024, no antithetic pairs), which must exist. On each, 3 policy terms (detached sum, final30, final10)
# = 3 policies, trained with the guidance's batch size and 32 flow times = 6 policies: final30_t2, final10_t2,
# sum_detach_t2, next to the 1/b_t and unweighted policies of that grid.
# The two final policies of a guidance share one GPU (lf_policy_pair.sbatch); the detached sums run alone and are
# submitted last. SUM_TIME sets their time limit (default: that of lf_policy.sbatch), e.g. SUM_TIME=72:00:00.
# Training only, to be evaluated afterwards. Seed 43.
# From the repository root:  bash runs/sbatches/lf_grid_t2_weight.sh
set -e

BATCHES="256 1024"
K=32
POLICY_COMMON="--utility matching --flow-times $K --q-min 2 --detach-policy-input --seed 43 --match-weight t_squared"

mkdir -p logs
for b in $BATCHES; do
  test -f checkpoints/runs/tc_b${b}_k$K/guidance.pt || { echo "checkpoints/runs/tc_b${b}_k$K/guidance.pt is missing"; exit 1; }
done
for b in $BATCHES; do
  RUN=tc_b${b}_k$K
  ARGS="$POLICY_COMMON --batch $b --policy-term final"
  RUN_A=$RUN POLICY_A=final30_t2 POLICY_ARGS_A="$ARGS --Q 30" \
  RUN_B=$RUN POLICY_B=final10_t2 POLICY_ARGS_B="$ARGS --Q 10" \
    sbatch --job-name=lf_final_t2_b$b runs/sbatches/lf_policy_pair.sbatch
done
for b in $BATCHES; do
  RUN=tc_b${b}_k$K POLICY=sum_detach_t2 POLICY_ARGS="$POLICY_COMMON --batch $b --policy-term sum --Q 30" \
    sbatch ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_t2_b$b runs/sbatches/lf_policy.sbatch
done
