#!/bin/bash
# Hodgkin-Huxley policies with the final term and the policy input not detached (the default of
# runs/scripts/training/train_hh_policy.py): the finite difference in the current of a sweep includes the reaction
# of the policy in the later sweeps. Same grid and settings as the final term of hh_grid.sh, on its posteriors
# (checkpoints/hh_runs/r<HI>/tc_b256_k32/flow.pt, which must exist):
#   24 policies, 32 stratified flow times, batch 256, 10,000 steps, seed 42, in 8 jobs of 3 (the three weights in
#   one process, hh_policy.sbatch):
#     2 ranges   0-10 (r10), 0-5 (r5)
#   x 2 steps    of the finite difference in the current: 5% (h5) and 10% (h10) of the range
#   x 2 lengths  3 and 5 sweeps per cell (q3, q5)
#   x 3 weights  1/b_t (invb), t^2 (t2), none
#   with lr 1e-3, named final_attached_<invb|t2|none>_lr1e-3_<h5|h10>_<q3|q5>; <name>.csv and <name>_val.csv as in
#   hh_grid.sh.
# A step simulates sweeps x (sweeps + 2) sweeps per cell instead of 3 x sweeps (15 instead of 9 with 3 sweeps, 35
# instead of 15 with 5), so a job takes longer than in hh_grid.sh; the time limit is 24 hours, and a job that ran
# into it is continued by submitting it again with --resume added to POLICY_ARGS.
# The sum over the sweeps with the policy input detached and a fixed number of sweeps (3 or 5) is sum_detach_* of
# hh_grid.sh.
# From the repository root:  bash runs/sbatches/hh_grid_attached.sh
set -e

B=256
K=32
RUN=tc_b${B}_k$K
POLICY_COMMON="--batch $B --flow-times $K --steps 10000 --seed 42 --lr 1e-3"

mkdir -p logs
for HI in 10 5; do
  [ -f checkpoints/hh_runs/r$HI/$RUN/flow.pt ] || { echo "checkpoints/hh_runs/r$HI/$RUN/flow.pt is missing"; exit 1; }
done
for HI in 10 5; do
  for sweeps in 3 5; do
    for pct in 5 10; do
      h=$(awk "BEGIN {print $HI * $pct / 100}")
      SUFFIX=lr1e-3_h${pct}_q$sweeps
      HI=$HI RUN=$RUN PREFIX=final_attached SUFFIX=$SUFFIX CONFIG=policy_final \
        POLICY_ARGS="$POLICY_COMMON --fd-step $h --sweeps $sweeps" \
        sbatch --job-name=hh_r${HI}_final_attached_$SUFFIX runs/sbatches/hh_policy.sbatch
    done
  done
done
