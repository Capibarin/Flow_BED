# iDAD baseline

Implicit Deep Adaptive Design (Ivanova et al. 2021, arXiv:2111.02329), ported from
github.com/desi-ivanova/idad to plain PyTorch (no pyro / mlflow). This folder sits outside `src/`. It only
*imports* from `flow_bed`: the simulators (via `build_sim`), the config loader, and `contrastive_terms` for sPCE / sNMC.

- `networks.py`: design network (sum or attention pooling, learned first design) and separable critic,
  with the iDAD PK architecture.
- `rollout.py`: rollouts on any `flow_bed` simulator, plus the InfoNCE, NWJ and sPCE (DAD) bounds.
- `train.py`: joint training. It follows iDAD's schedule: critic warm-up on random designs, then Adam with
  ReduceLROnPlateau, and the final network is the result.
- `evaluate.py`: sPCE / sNMC of a checkpoint with large L, optionally for other horizons T.
- `configs/`: PK with InfoNCE, NWJ and DAD, using the settings from the iDAD README; `pk_eval.yaml` is the final evaluation.
  `atmos_{free,incremental}_infonce.yaml`: atmospheric source inversion. It has no likelihood, so there is no sPCE /
  sNMC and `evaluate.py` does not apply; the networks read the simulator's design rows (`net_input: design`).

```bash
.venv/bin/python -m baselines.idad.train --config baselines/idad/configs/pk_infonce.yaml
.venv/bin/python -m baselines.idad.evaluate --config baselines/idad/configs/pk_eval.yaml
.venv/bin/python -m pytest baselines/idad/tests -q
```

Other simulators: set `simulator` (and `sim_settings`, e.g. `sigma`/`m` for location finding). Designs are
eps = box tanh(u / 2) for simulators with a `design_box`; this is exactly iDAD's 24 sigmoid(u) for PK. Otherwise eps = u, and
`order_design` (SIR, atmospheric source) is applied. The architecture is iDAD's PK one. iDAD used other settings for its location
finding (attention design network) and SIR (LSTM) experiments, so those need new configs, or new networks for SIR.
