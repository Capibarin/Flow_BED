#!/bin/bash
# Grid: guidance trained with the t^2-weighted loss for 400, 800 and 1600 epochs x 8 policies with the matching
# utility (4 policy terms x weight 1/b_t or none) = 24 policies. Submits every job at once; each starts when its
# input exists (one prior -> a guidance per training length -> its policies). Training only: the checkpoints are in
# checkpoints/lf_runs/prior and checkpoints/lf_runs/t2_e<epochs>, to be evaluated afterwards (lf_eval.sbatch or
# runs/scripts/evaluation). Seeds: prior 42 (prior.yaml), guidance 1 (flow_attn.yaml), policies 43.
# From the repository root:  bash runs/sbatches/lf_grid.sh
set -e

EPOCHS="400 800 1600"
FLOW_ARGS="--loss-weight t_squared --q-min 1 --seed 1"
POLICY_COMMON="--utility matching --flow-times 8 --q-min 2 --seed 43"
declare -A TERMS=(
  [sum_detach]="--policy-term sum --detach-policy-input"
  [sum]="--policy-term sum"
  [final30]="--policy-term final --detach-policy-input --Q 30"
  [final10]="--policy-term final --detach-policy-input --Q 10"
)
declare -A WEIGHTS=(
  [invb]="--match-weight inv_b"
  [none]="--match-weight none"
)

mkdir -p logs
prior=$(sbatch --parsable runs/sbatches/lf_prior.sbatch)
for e in $EPOCHS; do
  RUN=t2_e$e
  guidance=$(RUN=$RUN FLOW_ARGS="$FLOW_ARGS --epochs $e" \
    sbatch --parsable --dependency=afterok:$prior runs/sbatches/lf_guidance.sbatch)
  for t in "${!TERMS[@]}"; do
    for w in "${!WEIGHTS[@]}"; do
      RUN=$RUN POLICY=${t}_$w POLICY_ARGS="$POLICY_COMMON ${TERMS[$t]} ${WEIGHTS[$w]}" \
        sbatch --dependency=afterok:$guidance runs/sbatches/lf_policy.sbatch
    done
  done
done
