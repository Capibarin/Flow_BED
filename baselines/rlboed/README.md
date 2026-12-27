# RL-BOED baseline

RL-BOED (Blau, Bonilla, Chades, Dezfouli, ICML 2022, arXiv:2202.00821), ported from github.com/csiro-mlai/RL-BOED
(garage + pyro) to plain PyTorch. Like `baselines/idad/`, this folder sits outside `src/` and only *imports* from
`flow_bed`: the simulators (via `build_sim`), the config loader and `contrastive_terms` for sPCE / sNMC.

- `env.py`: the batched hidden-parameter MDP. theta_0 and L contrastive samples are drawn per episode, and the reward
  is the increment of the sPCE (paper Eq. 13). The rewards of an episode sum exactly to its sPCE.
- `networks.py`: the sum-pooled history encoder (128-128 -> 64, ReLU), the tanh-Gaussian policy and the REDQ
  Q-ensemble.
- `train.py`: REDQ / SAC with a replay buffer, automatic entropy tuning and Polyak target networks. It logs sPCE / sNMC
  of the stochastic and the deterministic policy. The final policy is the result.
- `evaluate.py`: sPCE / sNMC of a checkpoint (stochastic or deterministic), also for other T.
- `train_scee.py`: RL-sCEE (Blau et al. 2023, arXiv:2305.18435), the same REDQ agent with the reward of the sequential
  cross-entropy estimator: r_t = log q'(theta | h_t) - log q'(theta | h_{t-1}) with a posterior flow q trained alongside
  (`PosteriorFlow` in `networks.py`). It needs only samples of the simulator, so it runs on implicit models
  (`configs/atmos_{free,incremental}_scee.yaml`: atmospheric source inversion). The paper has no public code; the
  port follows its Algorithm 1 and Appendices C and F.1.
- `configs/pk_redq.yaml`: PK with T = 5 and RL-BOED's source-location settings (L = 1e5, 20001 epochs of 100
  episodes, 64 updates of 4096 per epoch, discount 0.9, ensemble 2). RL-BOED itself has no PK experiment.

```bash
.venv/bin/python -m baselines.rlboed.train --config baselines/rlboed/configs/pk_redq.yaml
.venv/bin/python -m baselines.rlboed.evaluate --config baselines/rlboed/configs/pk_eval.yaml
.venv/bin/python -m pytest baselines/rlboed/tests -q
```

Differences from the original:
- No observation normalisation: the networks see the actions in (-1, 1) and the raw outcomes y.
- The policy sees only the pooled history, without the step index or the likelihood vector C_t.
- `ent_anneal_rate` is not ported.
- On an L4, one PK run takes about 3.5 h alone, and about 12 h when 5 share the GPU.

The PK comparison of all methods on shared rollouts is `runs/scripts/evaluation/benchmark_pk.py`.
