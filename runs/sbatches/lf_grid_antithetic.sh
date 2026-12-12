#!/bin/bash
# The grid of lf_grid_flow_times.sh on guidances trained with the antithetic loss (--antithetic: every history and flow
# time at the noise sample theta_0 and at -theta_0): the 1/b_t loss in its expanded form (--loss-weight
# t_over_c_expanded) with 32 flow times per history (--flow-times 32) and a batch of 256 or 1024 histories, 400 epochs
# = 2 guidances (checkpoints/runs/tc_b<batch>_k32_anti). On each, 3 policy terms (detached sum, final30, final10) x 2
# weights of the matching utility (1/b_t, none) = 6 policies, trained with the guidance's batch size and 32 flow
# times = 12 policies, their utility with the same antithetic pairs (--antithetic).
# A guidance that already exists (checkpoints/runs/tc_b<batch>_k32_anti/guidance.pt, e.g. copied from another machine) is
# used as it is; otherwise it is trained first, on the prior of lf_grid.sh (checkpoints/runs/prior/prior.pt), and its
# policies start when it has finished. The final policies run two per GPU (the two weights of one term, see
# lf_policy_pair.sbatch); the detached sums run alone and are submitted last. SUM_TIME sets their time limit
# (default: that of lf_policy.sbatch), e.g. SUM_TIME=72:00:00. Training only, to be evaluated afterwards.
# Seeds: guidance 1 (flow_attn.yaml), policies 43.
# From the repository root:  bash runs/sbatches/lf_grid_antithetic.sh
set -e

BATCHES="256 1024"
K=32
FLOW_ARGS="--loss-weight t_over_c_expanded --flow-times $K --antithetic --q-min 1 --epochs 400 --seed 1"
POLICY_COMMON="--utility matching --flow-times $K --antithetic --q-min 2 --detach-policy-input --seed 43"
INVB="--match-weight inv_b"
NONE="--match-weight none"

mkdir -p logs
declare -A DEP
for b in $BATCHES; do
  RUN=tc_b${b}_k${K}_anti
  if [ -f checkpoints/runs/$RUN/guidance.pt ]; then
    DEP[$b]=""
  else
    test -f checkpoints/runs/prior/prior.pt || { echo "checkpoints/runs/prior/prior.pt is missing"; exit 1; }
    guidance=$(RUN=$RUN FLOW_ARGS="$FLOW_ARGS --batch $b" sbatch --parsable runs/sbatches/lf_guidance.sbatch)
    DEP[$b]="--dependency=afterok:$guidance"
  fi
  for q in 30 10; do
    ARGS="$POLICY_COMMON --batch $b --policy-term final --Q $q"
    RUN_A=$RUN POLICY_A=final${q}_invb POLICY_ARGS_A="$ARGS $INVB" \
    RUN_B=$RUN POLICY_B=final${q}_none POLICY_ARGS_B="$ARGS $NONE" \
      sbatch ${DEP[$b]} --job-name=lf_final${q}_b${b}_anti runs/sbatches/lf_policy_pair.sbatch
  done
done
for b in $BATCHES; do
  RUN=tc_b${b}_k${K}_anti
  ARGS="$POLICY_COMMON --batch $b --policy-term sum --Q 30"
  RUN=$RUN POLICY=sum_detach_invb POLICY_ARGS="$ARGS $INVB" \
    sbatch ${DEP[$b]} ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_invb_b${b}_anti runs/sbatches/lf_policy.sbatch
  RUN=$RUN POLICY=sum_detach_none POLICY_ARGS="$ARGS $NONE" \
    sbatch ${DEP[$b]} ${SUM_TIME:+--time=$SUM_TIME} --job-name=lf_sum_none_b${b}_anti runs/sbatches/lf_policy.sbatch
done
