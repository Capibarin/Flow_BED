#!/bin/bash
# SIR grid: prior -> posterior -> policies, 18 jobs.
#   1 prior      (checkpoints/sir_runs/prior/prior.pt; seed 1)
#   1 posterior  (checkpoints/sir_runs/tc_b256_k32/flow.pt): the 1/b_t loss in its expanded form with 32 stratified
#                flow times per history, batch 256, 400 epochs, lr 1e-3, no EMA, seed 1
#   48 policies on it with the matching utility, 32 stratified flow times, batch 256, seed 42, in 16 jobs of 3
#   (the three weights on one GPU, sir_policy_weights.sbatch):
#     2 terms    final term on the full history (policy_finalq.yaml), detached sum (policy_sumdetach.yaml)
#   x 2 lr       1e-4, 1e-3
#   x 2 windows  of the design gradient d y / d tau: +-0.5 time units (h05) and +-0.01, iDAD's gradient (h001)
#   x 2 lengths  50 and 400 epochs
#   x 3 weights  1/b_t (invb), t^2 (t2), none
#   named <final|sum_detach>_<invb|t2|none>_lr<lr>_<h05|h001>_e<epochs>; each writes its loss of every step to
#   <name>.csv next to the checkpoint (columns step, epoch, q, loss, lr, seconds, tau) and its output to
#   train_<name>.log.
# A prior or posterior that already exists is used as it is; otherwise it is trained first and the jobs that need it
# start when it has finished. Training only, to be evaluated afterwards.
# From the repository root:  bash runs/sbatches/sir_grid.sh
set -e

B=256
K=32
RUN=tc_b${B}_k$K
FLOW_ARGS="--loss-weight t_over_c_expanded --batch $B --flow-times $K --epochs 400 --ema-decay 0 --seed 1"
POLICY_COMMON="--batch $B --seed 42"

mkdir -p logs
DEP=""
if [ ! -f checkpoints/sir_runs/$RUN/flow.pt ]; then
  PDEP=""
  if [ ! -f checkpoints/sir_runs/prior/prior.pt ]; then
    prior=$(PRIOR_ARGS="--seed 1" sbatch --parsable runs/sbatches/sir_prior.sbatch)
    PDEP="--dependency=afterok:$prior"
  fi
  flow=$(RUN=$RUN FLOW_ARGS="$FLOW_ARGS" sbatch --parsable $PDEP --job-name=sir_flow_$RUN runs/sbatches/sir_flow.sbatch)
  DEP="--dependency=afterok:$flow"
fi

policies() {  # PREFIX SUFFIX CONFIG ARGS: the three weights in one job
  RUN=$RUN PREFIX=$1 SUFFIX=$2 CONFIG=$3 POLICY_ARGS="$POLICY_COMMON $4" \
    sbatch $DEP --job-name=sir_$1_$2 runs/sbatches/sir_policy_weights.sbatch
}
for epochs in 50 400; do
  for win in 0.5 0.01; do
    h=h${win/./}
    for lr in 1e-4 1e-3; do
      ARGS="--utility matching --flow-times $K --lr $lr --dy-window $win --epochs $epochs"
      policies final lr${lr}_${h}_e$epochs policy_finalq "$ARGS"
      policies sum_detach lr${lr}_${h}_e$epochs policy_sumdetach "$ARGS"
    done
  done
done
