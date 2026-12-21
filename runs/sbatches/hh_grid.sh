#!/bin/bash
# Hodgkin-Huxley grid: data -> prior -> posterior -> policies for the current ranges [0, 10] and [0, 5] uA/cm^2.
#   per range  1 data set   (checkpoints/hh_runs/r<HI>/data)
#              1 posterior  (checkpoints/hh_runs/r<HI>/tc_b256_k32/flow.pt): the 1/b_t loss in its expanded form with
#                           32 stratified flow times per history, batch 256, 400 epochs, lr 1e-3, seed 1
#   1 prior for both ranges (checkpoints/hh_runs/prior/prior.pt; seed 1)
#   96 policies with the matching utility, 32 stratified flow times, batch 256, 10,000 steps, seed 42, in 32 jobs of
#   3 (the three weights in one process, hh_policy.sbatch):
#     2 ranges   0-10 (r10), 0-5 (r5)
#   x 2 terms    final term on the full history (policy_final.yaml), sum over the sweeps (policy_sumdetach.yaml),
#                both with the policy input detached (--detach-history)
#   x 2 lr       1e-3, 1e-4
#   x 2 steps    of the finite difference in the current: 5% (h5) and 10% (h10) of the range, i.e. 0.5 and 1.0
#                uA/cm^2 for 0-10, 0.25 and 0.5 for 0-5
#   x 2 lengths  3 and 5 sweeps per cell (q3, q5)
#   x 3 weights  1/b_t (invb), t^2 (t2), none
#   named <final|sum_detach>_<invb|t2|none>_lr<lr>_<h5|h10>_<q3|q5>; each writes <name>.csv (loss of every step) and
#   <name>_val.csv (our bound on held-out cells, for the policy and for random currents) next to the checkpoint.
# Data, prior or posterior that already exist are used as they are (a posterior copied to its place needs neither
# data nor prior); otherwise they are made first and the jobs that need them start when they have finished.
# Every job has a time limit of 24 hours. Training only, to be evaluated afterwards
# (runs/scripts/evaluation/eval_hh_designs.py).
# From the repository root:  bash runs/sbatches/hh_grid.sh
set -e

B=256
K=32
RUN=tc_b${B}_k$K
FLOW_ARGS="--loss-weight t_over_c_expanded --batch $B --flow-times $K --epochs 400 --seed 1"
POLICY_COMMON="--batch $B --flow-times $K --steps 10000 --seed 42"

mkdir -p logs
PRIOR_DEP=""
for HI in 10 5; do
  DEP=""
  if [ ! -f checkpoints/hh_runs/r$HI/$RUN/flow.pt ]; then
    NEED=""
    if [ ! -f checkpoints/hh_runs/prior/prior.pt ] && [ -z "$PRIOR_DEP" ]; then
      PRIOR_DEP=$(PRIOR_ARGS="--seed 1" sbatch --parsable runs/sbatches/hh_prior.sbatch)
    fi
    [ -n "$PRIOR_DEP" ] && NEED=":$PRIOR_DEP"
    if [ ! -f checkpoints/hh_runs/r$HI/data/train_y.pt ] || [ ! -f checkpoints/hh_runs/r$HI/data/test_y.pt ]; then
      NEED="$NEED:$(HI=$HI sbatch --parsable --job-name=hh_data_r$HI runs/sbatches/hh_data.sbatch)"
    fi
    flow=$(HI=$HI RUN=$RUN FLOW_ARGS="$FLOW_ARGS" sbatch --parsable ${NEED:+--dependency=afterok$NEED} \
           --job-name=hh_flow_r$HI runs/sbatches/hh_flow.sbatch)
    DEP="--dependency=afterok:$flow"
  fi

  policies() {  # PREFIX SUFFIX CONFIG ARGS: the three weights in one job
    HI=$HI RUN=$RUN PREFIX=$1 SUFFIX=$2 CONFIG=$3 POLICY_ARGS="$POLICY_COMMON $4" \
      sbatch $DEP --job-name=hh_r${HI}_$1_$2 runs/sbatches/hh_policy.sbatch
  }
  for sweeps in 3 5; do
    for pct in 5 10; do
      h=$(awk "BEGIN {print $HI * $pct / 100}")
      for lr in 1e-3 1e-4; do
        ARGS="--fd-step $h --lr $lr --sweeps $sweeps"
        policies final lr${lr}_h${pct}_q$sweeps policy_final "$ARGS --detach-history"
        policies sum_detach lr${lr}_h${pct}_q$sweeps policy_sumdetach "$ARGS"
      done
    done
  done
done
