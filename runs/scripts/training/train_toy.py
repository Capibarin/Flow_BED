"""Train the prior flow and the likelihood-guidance model on the toy linear-Gaussian problem.

All settings come from the YAML file given by --config (required, the only argument); every field of
ToyConfig in flow_bed.schemas must be in it, and unknown keys are errors (see flow_bed.config).

    python runs/scripts/training/train_toy.py --config runs/configs/toy/toy.yaml
"""

from __future__ import annotations

import torch

from flow_bed.config import parse_config
from flow_bed.models import LikelihoodGuidanceModel, PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.schemas import ToyConfig
from flow_bed.simulators import LinearGaussian


def main(argv: list[str] | None = None) -> None:
    args = parse_config(ToyConfig, argv, description=__doc__.split("\n")[0])

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    sim = LinearGaussian(args.dim, args.noise)

    # 1) prior flow: velocity + score
    prior = PriorFlowModel(args.dim, hidden_dims=args.hidden_dims, activation=args.activation).to(dev)
    opt = torch.optim.Adam(prior.parameters(), lr=args.lr)
    for step in range(args.steps):
        loss = prior.shared_step(sim.sample_prior(args.batch, dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"[prior]    step {step:5d}  loss {loss.item():.4f}")

    # 2) guidance on top of the frozen prior, random number of observations per batch
    encoder = HistoryEncoder(y_dim=1, eps_dim=args.dim, hidden_dims=args.hidden_dims, activation=args.activation)
    guidance = LikelihoodGuidanceModel(prior, encoder, hidden_dims=args.hidden_dims, activation=args.activation).to(dev)
    opt = torch.optim.Adam([p for p in guidance.parameters() if p.requires_grad], lr=args.lr)  # encoder + net
    for step in range(args.steps):
        n_obs = int(torch.randint(1, args.max_obs + 1, ()))
        loss = guidance.shared_step(sim.sample_joint(args.batch, n_obs, dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"[guidance] step {step:5d}  loss {loss.item():.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"args": {**vars(args), "out": str(args.out)}, "prior": prior.state_dict(), "guidance": guidance.state_dict()},
        args.out,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
