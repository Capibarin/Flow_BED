The following training setups are available.


# 1a) from scratch: prior (50 x 1000 steps), then encoder + guidance (400 x 1000 steps)
python scripts/train_lf_flow.py --config configs/lf/flow_attn.yaml --out checkpoints/lf_flow_attn.pt

# 1b) or reuse the frozen prior of an existing flow checkpoint (encoder + guidance only, ~3 h);
# with prior_silu.pt this reproduces s1_400k_attn.pt
python scripts/train_lf_flow.py --config configs/lf/flow_attn.yaml --out checkpoints/lf_flow_attn.pt \
    --init-prior checkpoints/train_curve_anneal_silu/ckpts/prior_silu.pt


# 2a) decoupled policy on the frozen flow (~2 days)
python scripts/train_lf_policy.py --config configs/lf/policy_div.yaml --flow-ckpt checkpoints/lf_flow_attn.pt \
    --policy-term final_random --out checkpoints/lf_policy_div_finalrandq.pt \
    --log-csv checkpoints/logs/lf_policy_div_finalrandq.csv

# 2b) or joint training from the flow (~2 days)
python scripts/train_lf_joint.py --config configs/lf/joint_div.yaml --init-flow checkpoints/lf_flow_attn.pt \
    --policy-term final_random --out checkpoints/lf_joint_div_finalrandq \
    --log-csv checkpoints/logs/lf_joint_div_finalrandq.csv


Every time you want to change files in src ask me first. If you change src files act as follows:
- Ask me if the changes are okay. 
- Run the experiments.


Change the README.md if not explicitly asked to. 