#!/bin/bash
# Grid of policies with the t^2-weighted matching objective (--match-weight t_squared) on existing guidances, next to
# the policies with weight 1/b_t and none of lf_grid.sh and lf_grid_fixed_q.sh. Nothing else is trained:
#   guidances of lf_grid.sh (checkpoints/runs/t2_e<epochs>, 400, 800 and 1600 epochs): 3 policy terms (detached sum, final30, final10)
#   = 9 policies
#   guidances of lf_grid_fixed_q.sh (checkpoints/runs/t2_fixq<Q>_e<epochs>, Q = 10 and 30): the final policy of the
#   same length = 6 policies
# Every guidance must exist. Policy seed 43, as in those grids.
# From the repository root:  bash runs/sbatches/lf_grid_t2_policy.sh
set -e

EPOCHS="400 800 1600"
LENGTHS="10 30"
POLICY_COMMON="--utility matching --flow-times 8 --q-min 2 --seed 43 --match-weight t_squared"
declare -A TERMS=(
  [sum_detach]="--policy-term sum --detach-policy-input"
  [final30]="--policy-term final --detach-policy-input --Q 30"
  [final10]="--policy-term final --detach-policy-input --Q 10"
)

for e in $EPOCHS; do
  for RUN in t2_e$e $(for q in $LENGTHS; do echo t2_fixq${q}_e$e; done); do
    test -f checkpoints/runs/$RUN/guidance.pt || { echo "checkpoints/runs/$RUN/guidance.pt is missing"; exit 1; }
  done
done
mkdir -p logs
for e in $EPOCHS; do
  RUN=t2_e$e
  for t in "${!TERMS[@]}"; do
    RUN=$RUN POLICY=${t}_t2 POLICY_ARGS="$POLICY_COMMON ${TERMS[$t]}" sbatch runs/sbatches/lf_policy.sbatch
  done
  for q in $LENGTHS; do
    RUN=t2_fixq${q}_e$e POLICY=final${q}_t2 POLICY_ARGS="$POLICY_COMMON ${TERMS[final$q]}" \
      sbatch runs/sbatches/lf_policy.sbatch
  done
done
