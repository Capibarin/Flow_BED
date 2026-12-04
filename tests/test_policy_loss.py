import torch

from flow_bed.models import LikelihoodGuidanceModel, PosteriorSampler, PriorFlowModel
from flow_bed.models.history_encoder import HistoryEncoder
from flow_bed.models.policy import Policy
from flow_bed.pipeline.policy_loss import (
    density_loss,
    divergence_loss,
    flow_time_point,
    gaussian_prior_score,
    j_bound_loss,
    j_loss,
    rollout,
)
from flow_bed.simulators.location_finding import LocationFinding


def setup(own_encoder=False):
    torch.manual_seed(0)
    sim = LocationFinding()
    prior = PriorFlowModel(sim.dim, hidden_dims=[8])
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    guidance = LikelihoodGuidanceModel(prior, encoder, hidden_dims=[8])
    policy_encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4) if own_encoder else encoder
    policy = Policy(policy_encoder, sim.eps_dim, [8], design_bound=5.0)
    return sim, prior, guidance, policy


def test_rollout_returns_the_final_history():
    sim, _, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    history = rollout(policy, guidance.encoder, sim, theta, 3)
    assert history.shape == (6, guidance.encoder.out_dim)
    sim, _, guidance, policy = setup(own_encoder=True)
    assert rollout(policy, guidance.encoder, sim, theta, 2).shape == (6, guidance.encoder.out_dim)


def test_divergence_loss_reaches_the_policy_through_the_history():
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    point = flow_time_point(prior, theta, torch.tensor([0.4]))
    for divergence in ("exact", "hutchinson"):
        policy.zero_grad()
        history = rollout(policy, guidance.encoder, sim, theta, 3, detach_policy_input=True)
        loss = divergence_loss(guidance, point, history, divergence=divergence)
        loss.backward()
        assert loss.isfinite()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())


def test_several_flow_times_average_the_single_ones():
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    history = rollout(policy, guidance.encoder, sim, theta, 3)
    taus = torch.tensor([0.2, 0.5, 0.9])
    torch.manual_seed(1)
    point = flow_time_point(prior, theta, taus)
    assert point.x.shape == (18, sim.dim) and torch.equal(point.taus(6), taus)
    torch.manual_seed(1)
    singles = [flow_time_point(prior, theta, tau) for tau in taus]  # same draws, one flow time at a time
    for divergence in ("exact", "hutchinson"):
        joint = divergence_loss(guidance, point, history, divergence=divergence)
        separate = [divergence_loss(guidance, single, history, divergence=divergence) for single in singles]
        assert torch.allclose(joint, torch.stack(separate).mean(), atol=1e-6)


def test_density_loss_is_finite_and_differentiable():
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(4, "cpu")
    history = rollout(policy, guidance.encoder, sim, theta, 2)
    loss = density_loss(PosteriorSampler(prior, guidance, solver="rk4", n_steps=2), theta, history)
    loss.backward()
    assert loss.isfinite() and any(p.grad is not None for p in policy.net.parameters())


def test_j_losses_reach_the_policy_and_average_the_flow_times():
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    taus = torch.tensor([0.2, 0.5, 0.9])
    torch.manual_seed(1)
    point = flow_time_point(prior, theta, taus)
    torch.manual_seed(1)
    singles = [flow_time_point(prior, theta, tau) for tau in taus]
    for loss_fn in (j_loss, j_bound_loss):
        policy.zero_grad()
        history = rollout(policy, guidance.encoder, sim, theta, 3)
        loss = loss_fn(guidance, prior, point, history)
        loss.backward()
        assert loss.isfinite()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.net.parameters())
        separate = torch.stack([loss_fn(guidance, prior, single, history) for single in singles]).mean()
        assert torch.allclose(loss, separate, atol=1e-6)


def test_j_losses_match_their_definitions():
    """j_loss = -omega E||w||^2 and j_bound = -omega E[2 <w, r> - ||w||^2] with r = u - (x + c s_prior) / tau (the
    score form, for checkpoints trained with the former score loss)."""
    sim, prior, guidance, policy = setup()
    guidance.prior_form = "score"
    theta = sim.sample_prior(6, "cpu")
    history = rollout(policy, guidance.encoder, sim, theta, 3).detach()
    point = flow_time_point(prior, theta, torch.tensor([0.3, 0.7]))
    t = point.tau[:, None]
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    c_t = lam**2 - lam_sp * t
    omega = t / c_t
    w = guidance(point.x, point.tau, history.repeat(2, 1))
    _, s_prior = prior(point.x, point.tau)
    u = theta.repeat(2, 1) + lam_sp / lam * point.theta0
    r = u - (point.x + c_t * s_prior) / t
    sq = w.pow(2).sum(-1, keepdim=True)
    assert torch.allclose(j_loss(guidance, prior, point, history), -(omega * sq).mean(), atol=1e-6)
    j = omega * (2 * (w * r).sum(-1, keepdim=True) - sq)
    assert torch.allclose(j_bound_loss(guidance, prior, point, history), -j.mean(), atol=1e-5)


def test_gaussian_prior_score_is_the_exact_marginal_score():
    """For theta ~ N(0, I) the path marginal is N(0, (tau^2 + lambda^2) I): check against autograd of its log density,
    and that j_bound with prior_field gaussian uses it."""
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    point = flow_time_point(prior, theta, torch.tensor([0.3, 0.7]))
    var = point.tau[:, None] ** 2 + prior.lambda_t(point.tau[:, None]) ** 2
    x = point.x.detach().requires_grad_(True)
    log_p = torch.distributions.Normal(0.0, var.sqrt()).log_prob(x).sum()
    (score,) = torch.autograd.grad(log_p, x)
    assert torch.allclose(gaussian_prior_score(prior, point.x, point.tau), score, atol=1e-6)
    history = rollout(policy, guidance.encoder, sim, theta, 3).detach()
    t = point.tau[:, None]
    c_t = prior.lambda_t(t) ** 2 - prior.lambda_sp_t(t) * t
    _, h = guidance.w_and_h(point.x, point.tau, history.repeat(2, 1))
    cross = (h * (point.theta0 / prior.lambda_t(t) + score)).sum(-1, keepdim=True)
    expected = (2 * c_t * cross + t * c_t * h.pow(2).sum(-1, keepdim=True)).mean()
    loss = j_bound_loss(guidance, prior, point, history, prior_field="gaussian")
    assert torch.allclose(loss, expected, atol=1e-5)


def test_guidance_loss_is_the_regression_onto_the_prior_velocity_residual():
    """loss = mean of ||u_t - v_prior(theta_t) - w||^2 (unweighted in t)."""
    torch.manual_seed(0)
    sim = LocationFinding()
    prior = PriorFlowModel(sim.dim, hidden_dims=[8])
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    guidance = LikelihoodGuidanceModel(prior, encoder, hidden_dims=[8], parametrization="h")
    theta, eps, y = sim.sample_joint(16, 3)
    torch.manual_seed(1)
    loss = guidance.shared_step((theta, eps, y))
    torch.manual_seed(1)
    theta0 = torch.randn_like(theta)
    t = torch.rand(16, 1)
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    x = t * theta + lam * theta0
    u = theta + lam_sp / lam * theta0
    v_prior, _ = prior(x, t[:, 0])
    w = guidance(x, t[:, 0], encoder(y, eps))
    assert torch.allclose(loss, ((u - v_prior - w) ** 2).mean(), atol=1e-6)


def test_j_bound_uses_the_prior_velocity_for_a_residual_guidance():
    sim, prior, guidance, policy = setup()
    assert guidance.prior_form == "velocity"
    theta = sim.sample_prior(6, "cpu")
    history = rollout(policy, guidance.encoder, sim, theta, 3).detach()
    point = flow_time_point(prior, theta, torch.tensor([0.3, 0.7]))
    t = point.tau[:, None]
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    omega = t / (lam**2 - lam_sp * t)
    w = guidance(point.x, point.tau, history.repeat(2, 1))
    v_prior, _ = prior(point.x, point.tau)
    r = theta.repeat(2, 1) + lam_sp / lam * point.theta0 - v_prior
    j = omega * (2 * (w * r).sum(-1, keepdim=True) - w.pow(2).sum(-1, keepdim=True))
    assert torch.allclose(j_bound_loss(guidance, prior, point, history), -j.mean(), atol=1e-5)
    # -J is the residual loss up to omega ||r||^2, which does not depend on the policy
    residual = (omega * (r - w).pow(2).sum(-1, keepdim=True)).mean()
    assert torch.allclose(residual - (omega * r.pow(2).sum(-1, keepdim=True)).mean(), -j.mean(), atol=1e-5)
