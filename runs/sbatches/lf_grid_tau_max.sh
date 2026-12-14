#!/bin/bash
# Policies with the 1/b_t weight of the matching utility and capped flow times (--match-weight inv_b --tau-max T:
# flow times stratified over (0, T) instead of (0, 1), i.e. the part of the bound below T) for T = 0.97 and 0.9, on the
# two guidances of lf_grid_flow_times.sh (checkpoints/runs/tc_b<batch>_k32: 1/b_t loss in its expanded form, 32 flow
# times per history, batch 256 or 1024, no antithetic pairs), which must exist. On each, 3 policy terms (detached sum,
# final30, final10) x 2 caps = 6 policies, trained with the guidance's batch size and 32 flow times = 12 policies:
# final30_invb_tmax97, final30_invb_tmax90, ..., next to the uncapped 1/b_t and unweighted policies of that grid.
# The two caps of a final term share one GPU (lf_policy_pair.sbatch); the detached sums run alone and are submitted
# last. SUM_TIME sets their time limit (default: that of lf_policy.sbatch), e.g. SUM_TIME=72:00:00.
# Training only, to be evaluated afterwards (on the full bound and sPCE, not the capped one). Seed 43.
# From the repository root:  bash runs/sbatches/lf_grid_tau_max.sh
set -e

BATCHES="256 1024"
K=32
POLICY_COMMON="--utility matching --flow-times $K --q-min 2 --detach-policy-input --seed 43 --match-weight inv_b"

mkdir -p logs
for b in $BATCHES; do
  test -f checkpoints/runs/tc_b${b}_k$K/guidance.pt || { echo "checkpoints/runs/tc_b${b}_k$K/guidance.pt is missing"; exit 1; }
done
for b in $BATCHES; do
  RUN=tc_b${b}_k$K
  for q in 30 10; do
    ARGS="$POLICY_COMMON --batch $b --policy-term final --Q $q"
    RUN_A=$RUN POLICY_A=final${q}_invb_tmax97 POLICY_ARGS_A="$ARGS --tau-max 0.97" \
    RUN_B=$RUN POLICY_B=final${q}_invb_tmax90 POLICY_ARGS_B="$ARGS --tau-max 0.9" \
      sbatch --job-name=lf_final${q}_tmax_b$b runs/sbatches/lf_policy_pair.sbatch
  done
done
for b in $BATCHES; do
  ARGS="$POLICY_COMMON --batch $b --policy-term sum --Q 30"
  RUN=tc_b${b}_k$K POLICY=sum_detach_invb_tmax97 POLICY_ARGS="$ARGS --tau-max 0.97" \
    sbatch ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_tmax97_b$b runs/sbatches/lf_policy.sbatch
  RUN=tc_b${b}_k$K POLICY=sum_detach_invb_tmax90 POLICY_ARGS="$ARGS --tau-max 0.9" \
    sbatch ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_tmax90_b$b runs/sbatches/lf_policy.sbatch
done
