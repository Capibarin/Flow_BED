#!/bin/bash
# Grid with fixed-length guidances: guidance trained with the t^2-weighted loss on histories of exactly Q observations
# (--fixed-q), Q = 10 and 30, for 400, 800 and 1600 epochs = 6 guidances; on each, the two policies of the same length
# (policy term final with that Q, matching utility with weight 1/b_t or none) = 12 policies. The prior is the one of
# lf_grid.sh (checkpoints/runs/prior/prior.pt), which must exist; it is not trained again. Submits every job at once;
# each policy starts when its guidance has finished. Training only: the checkpoints are in
# checkpoints/runs/t2_fixq<Q>_e<epochs>, to be evaluated afterwards. Seeds: guidance 1 (flow_attn.yaml), policies 43.
# From the repository root:  bash runs/sbatches/lf_grid_fixed_q.sh
set -e

EPOCHS="400 800 1600"
LENGTHS="10 30"
FLOW_ARGS="--loss-weight t_squared --fixed-q --seed 1"
POLICY_COMMON="--utility matching --flow-times 8 --policy-term final --detach-policy-input --seed 43"
declare -A WEIGHTS=(
  [invb]="--match-weight inv_b"
  [none]="--match-weight none"
)

test -f checkpoints/runs/prior/prior.pt || { echo "checkpoints/runs/prior/prior.pt is missing"; exit 1; }
mkdir -p logs
for q in $LENGTHS; do
  for e in $EPOCHS; do
    RUN=t2_fixq${q}_e$e
    guidance=$(RUN=$RUN FLOW_ARGS="$FLOW_ARGS --Q $q --epochs $e" sbatch --parsable runs/sbatches/lf_guidance.sbatch)
    for w in "${!WEIGHTS[@]}"; do
      RUN=$RUN POLICY=final${q}_$w POLICY_ARGS="$POLICY_COMMON --Q $q ${WEIGHTS[$w]}" \
        sbatch --dependency=afterok:$guidance runs/sbatches/lf_policy.sbatch
    done
  done
done
