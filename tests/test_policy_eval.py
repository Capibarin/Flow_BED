import math

import pytest
import torch

from flow_bed.models import LikelihoodGuidanceModel, PosteriorSampler, PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.policy_eval import METRICS, contrastive_bounds, evaluate_policy
from flow_bed.pipeline.true_posterior import log_lik
from flow_bed.schemas import EvalMetric
from flow_bed.simulators import SIR, LinearGaussian, Pharmacokinetic
from flow_bed.simulators.location_finding import LocationFinding


def setup(sim):
    torch.manual_seed(0)
    prior = PriorFlowModel(sim.dim, hidden_dims=[8])
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    guidance = LikelihoodGuidanceModel(prior, encoder, hidden_dims=[8])
    policy = Policy(encoder, sim.eps_dim, [8], design_bound=1.0, bound_type="coord")
    return prior, guidance, policy, PosteriorSampler(prior, guidance, solver="rk4", n_steps=2)


PK_METRICS = [m for m in METRICS if m != "true_eig"]  # PK has no analytic EIG


def run(sim, models, metrics=PK_METRICS, spce_contrastive=50):
    prior, guidance, policy, sampler = models
    return evaluate_policy(
        policy, guidance, prior, sampler, sim, list(metrics), q=3, batch=8, n_tau=4, divergence="hutchinson",
        prior_field="learned", spce_contrastive=spce_contrastive, seed=7, device=torch.device("cpu"),
    )


def test_evaluation_is_reproducible_and_leaves_the_random_stream_alone():
    sim = Pharmacokinetic()
    models = setup(sim)
    torch.manual_seed(123)
    before = torch.rand(3)
    torch.manual_seed(123)
    first = run(sim, models)
    after = torch.rand(3)
    assert torch.equal(before, after)  # the training stream is untouched
    assert run(sim, models) == first  # same validation set, same policy -> same metrics
    assert set(first) == {"eig_div", "eig_j", "j_bound", "ba", "spce", "snmc"}
    assert all(math.isfinite(v) for v in first.values())
    assert first["spce"] <= math.log(51) + 1e-6


def test_location_finding_likelihood_matches_the_true_posterior_code():
    sim = LocationFinding()
    theta, eps, y = sim.sample_joint(5, 4)
    expected = torch.stack([log_lik(sim, theta[b], y[b, :, 0], eps[b]) for b in range(5)])
    assert torch.allclose(sim.log_likelihood(theta, eps, y), expected, atol=1e-5)


def test_spce_grows_with_informative_data():
    """A noiseless-ish experiment (many observations) has a larger sPCE than a single one."""
    sim = Pharmacokinetic()
    torch.manual_seed(0)
    theta = sim.sample_prior(64)
    few = sim.sample_design(64, 1)
    many = sim.sample_design(64, 10)
    spce_many = contrastive_bounds(sim, theta, many, sim.simulate(theta, many), 2000)[0].mean()
    assert spce_many > contrastive_bounds(sim, theta, few, sim.simulate(theta, few), 2000)[0].mean()


def test_only_the_requested_metrics_are_computed_and_they_match_the_full_run():
    sim = Pharmacokinetic()
    models = setup(sim)
    full = run(sim, models)
    part = run(sim, models, metrics=["j_bound", "spce"])
    assert set(part) == {"j_bound", "spce"} and part == {k: full[k] for k in part}
    assert run(sim, models, metrics=["eig_j"], spce_contrastive=None) == {"eig_j": full["eig_j"]}


def test_invalid_metric_requests_are_rejected():
    sim = Pharmacokinetic()
    models = setup(sim)
    with pytest.raises(ValueError, match="unknown"):
        run(sim, models, metrics=["eig"])
    with pytest.raises(ValueError, match="spce"):
        run(sim, models, metrics=["spce"], spce_contrastive=None)
    sir = SIR(n_paths=8, sde_dt=0.05, save_dt=0.5)
    with pytest.raises(ValueError, match="spce"):
        run(sir, setup(sir), metrics=["spce"])


def test_the_config_metrics_are_the_evaluated_ones():
    assert set(EvalMetric.__args__) == set(METRICS)


def test_linear_gaussian_analytic_eig():
    sim = LinearGaussian(dim=2, noise=0.5)
    eps = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]])
    assert torch.allclose(sim.analytic_eig(eps), torch.tensor([math.log(1 + 2 / 0.25)]))
    assert math.isclose(LinearGaussian.optimal_eig(2, 0.5, 4), math.log(1 + 2 / 0.25))
    torch.manual_seed(0)  # sPCE with many contrastive samples approaches the analytic EIG from below
    theta = sim.sample_prior(256)
    y = sim.simulate(theta, eps.expand(256, -1, -1))
    lower, upper = (v.mean().item() for v in contrastive_bounds(sim, theta, eps.expand(256, -1, -1), y, 20000))
    assert lower <= math.log(20001) and abs(lower - math.log(9)) < 0.15
    assert upper >= lower and abs(upper - math.log(9)) < 0.15  # sNMC: at large L both are close to the EIG


def test_snmc_brackets_the_exact_eig_of_random_designs():
    sim = LinearGaussian(dim=2, noise=0.5)
    torch.manual_seed(1)
    theta, eps, y = sim.sample_joint(8192, 4)
    exact = sim.analytic_eig(eps).mean().item()
    for n in (5, 20):  # few contrastive samples: the bracket is wider than the Monte Carlo error
        lower, upper = (v.mean().item() for v in contrastive_bounds(sim, theta, eps, y, n))
        assert lower < exact < upper
