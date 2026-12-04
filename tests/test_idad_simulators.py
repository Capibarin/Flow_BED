import math

import pytest
import torch

from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.builders import build_sim
from flow_bed.pipeline.policy_loss import rollout
from flow_bed.simulators import SIR, Pharmacokinetic


def test_pk_mean_matches_the_formula_and_its_equal_rate_limit():
    torch.manual_seed(0)
    sim = Pharmacokinetic()
    theta, eps = sim.sample_prior(5), sim.sample_design(5, 4)
    k_a, k_e, v = sim.params(theta)[:, None, :].unbind(-1)
    tau = 12 * (1 + eps[..., 0])
    direct = 400 / v * k_a / (k_a - k_e) * (torch.exp(-k_e * tau) - torch.exp(-k_a * tau))
    assert torch.allclose(sim.mean(theta, eps)[..., 0], direct, rtol=1e-4)
    # k_a = k_e: z = D_V / V k tau e^{-k tau}
    theta_eq = torch.tensor([[0.0, (0.0 - math.log(0.1)) / math.sqrt(0.05), 0.0]])
    z = sim.mean(theta_eq, torch.tensor([[[0.0]]]))  # tau = 12, k = 1, V = 20
    assert torch.allclose(z, torch.tensor(400 / 20 * 12 * math.exp(-12)), rtol=1e-5)


def test_pk_noise_and_likelihood():
    torch.manual_seed(0)
    sim = Pharmacokinetic()
    theta = sim.sample_prior(1).expand(200_000, -1)
    eps = torch.full((200_000, 1, 1), -0.5)  # tau = 6
    y = sim.simulate(theta, eps)
    z = sim.mean(theta[:1], eps[:1])
    assert torch.allclose(y.mean(), z, rtol=2e-2) and torch.allclose(y.var(), 0.01 * z**2 + 0.1, rtol=3e-2)
    var = 0.01 * z**2 + 0.1
    expected = torch.distributions.Normal(z, var.sqrt()).log_prob(y[:3]).sum((-2, -1))
    assert torch.allclose(sim.log_likelihood(theta[:3], eps[:3], y[:3]), expected, atol=1e-5)


def test_pk_observation_is_differentiable_in_the_design():
    sim = Pharmacokinetic()
    eps = torch.zeros(4, 2, 1, requires_grad=True)
    sim.simulate(sim.sample_prior(4), eps).sum().backward()
    assert torch.isfinite(eps.grad).all() and (eps.grad != 0).all()


@pytest.fixture(scope="module")
def sir():
    return SIR(n_paths=64, sde_dt=0.01, save_dt=0.1, seed=0)


def test_sir_paths_are_shared_by_all_observations_of_a_sample(sir):
    torch.manual_seed(0)
    theta = sir.sample_prior(8)
    eps = sir.sample_design(8, 3)
    y1 = sir.simulate(theta, eps)
    assert torch.equal(sir.simulate(theta, eps), y1)  # the same path on every call
    y_split = torch.cat([sir.simulate(theta, eps[:, k : k + 1]) for k in range(3)], dim=1)
    assert torch.equal(y_split, y1)
    _, paths, _ = sir.bank("cpu")
    assert paths.shape == (64, 1001) and torch.all(paths[:, 0] == 2) and (paths >= 0).all() and (paths <= 500).all()
    start = sir.simulate(theta, torch.full((8, 1, 1), -1.0))  # tau = 0.01: still close to I(0) = 2
    assert (start - 2).abs().max() < 2


def test_sir_interpolates_the_path_and_its_gradient_is_the_slope(sir):
    theta = sir.sample_prior(4)
    _, paths, _ = sir.bank("cpu")
    path = paths[sir.path_index(theta)]
    eps = ((torch.full((4, 1, 1), 30.05) - 0.01) / (99.99 - 0.01) * 2 - 1).requires_grad_(True)  # tau = 30.05
    y = sir.simulate(theta, eps)
    assert torch.allclose(y[:, 0, 0], (path[:, 300] + path[:, 301]) / 2, atol=1e-3)
    y.sum().backward()
    slope = (path[:, 301] - path[:, 300]) / 0.1 * (99.99 - 0.01) / 2  # dI/dtau * dtau/deps
    assert torch.allclose(eps.grad[:, 0, 0], slope, rtol=1e-4, atol=1e-4)


def test_sir_rejects_theta_not_from_its_bank(sir):
    with pytest.raises(ValueError, match="sample_prior"):
        sir.simulate(torch.randn(3, 2), sir.sample_design(3))


def test_sir_bank_is_reproducible_and_the_epidemic_grows(sir):
    other = SIR(n_paths=64, sde_dt=0.01, save_dt=0.1, seed=0)
    assert torch.equal(other.bank("cpu")[1], sir.bank("cpu")[1])
    theta, paths, _ = sir.bank("cpu")
    beta, gamma = sir.params(theta).unbind(-1)
    fast = beta / gamma > 3  # R0 > 3: most epidemics take off
    assert paths[fast].max(1).values.median() > 50


def test_build_sim_selects_the_idad_simulators():
    assert isinstance(build_sim({"simulator": "pharmacokinetic"}), Pharmacokinetic)
    sim = build_sim({"simulator": "sir", "n_paths": 10, "sde_dt": 0.05, "save_dt": 0.5, "path_seed": 3})
    assert isinstance(sim, SIR) and (sim.n_paths, sim.sde_dt, sim.save_dt, sim.seed) == (10, 0.05, 0.5, 3)


def test_sir_policy_designs_increase_in_time(sir):
    torch.manual_seed(0)
    assert torch.equal(sir.order_design(torch.tensor([[[0.0]]]), None), torch.tensor([[[0.0]]]))  # half of (-1, 1)
    assert torch.equal(sir.order_design(torch.tensor([[[0.0]]]), torch.tensor([[[0.5]]])), torch.tensor([[[0.75]]]))
    encoder = HistoryEncoder(sir.y_dim, sir.eps_dim, hidden_dims=[8], embed_dim=4)
    policy = Policy(encoder, sir.eps_dim, [8], design_bound=1.0, bound_type="coord")
    designs = []
    simulate = sir.simulate

    def record(theta, eps):
        designs.append(eps)
        return simulate(theta, eps)

    sir.simulate = record
    try:
        h = rollout(policy, encoder, sir, sir.sample_prior(6), 5)
    finally:
        del sir.simulate
    eps = torch.cat(designs, dim=1)[..., 0]
    assert (eps.diff(dim=1) > 0).all() and (eps > -1).all() and (eps < 1).all()
    h.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())


def test_simulator_interface_defaults():
    from flow_bed.simulators import LinearGaussian, Pharmacokinetic, Simulator

    for sim in (LinearGaussian(dim=2), Pharmacokinetic(), SIR(n_paths=64, sde_dt=0.1, save_dt=0.1)):
        assert isinstance(sim, Simulator)
        sim.prepare("cpu")
        theta, eps, y = sim.training_joint(5, 3, "cpu")
        assert theta.shape == (5, sim.dim) and eps.shape == (5, 3, sim.eps_dim) and y.shape == (5, 3, sim.y_dim)
