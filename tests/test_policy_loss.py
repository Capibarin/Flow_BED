import pytest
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


def test_rollout_prefixes_end_with_the_final_history():
    sim, _, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    torch.manual_seed(1)
    final = rollout(policy, guidance.encoder, sim, theta, 3)
    torch.manual_seed(1)
    prefixes = rollout(policy, guidance.encoder, sim, theta, 3, prefixes=True)
    assert prefixes.shape == (3, 6, guidance.encoder.out_dim)
    torch.testing.assert_close(prefixes[-1], final)
    torch.manual_seed(1)
    greedy = rollout(policy, guidance.encoder, sim, theta, 3, detach_policy_input=True, greedy=True, prefixes=True)
    torch.testing.assert_close(greedy, prefixes)  # greedy changes the gradients only


class RecordingSim:
    """``sim`` that keeps every observation it simulates, to take gradients with respect to them."""

    def __init__(self, sim):
        self.sim, self.ys, self.xis = sim, [], []

    def __getattr__(self, name):
        return getattr(self.sim, name)

    def simulate(self, theta, xi):
        self.xis.append(xi)
        self.ys.append(self.sim.simulate(theta, xi))
        return self.ys[-1]


class ChainSim(RecordingSim):
    """``RecordingSim`` whose designs add up, like incremental motion: xi_t = xi_{t-1} + raw_t."""

    def order_design(self, raw, previous):
        return raw if previous is None else previous + raw


def test_detach_previous_design_false_keeps_the_design_chain_but_not_the_policy_input():
    sim, _, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    for detach_previous, chained in ((True, False), (False, True)):
        rec = ChainSim(sim)
        rollout(policy, guidance.encoder, rec, theta, 3, detach_policy_input=True,
                detach_previous_design=detach_previous)
        to_first = torch.autograd.grad(rec.xis[2].sum(), rec.xis[0], allow_unused=True, retain_graph=True)[0]
        assert (to_first is not None) == chained  # design 3 = design 1 + raw_2 + raw_3 when chained
        to_obs = torch.autograd.grad(rec.xis[2].sum(), rec.ys[:2], allow_unused=True)
        assert all(g is None for g in to_obs)  # the policy's input stays cut
    with pytest.raises(ValueError, match="greedy"):
        rollout(policy, guidance.encoder, ChainSim(sim), theta, 2, detach_policy_input=True,
                detach_previous_design=False, greedy=True)


def test_greedy_histories_reach_only_their_own_observation():
    sim, _, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    for greedy in (False, True):
        rec = RecordingSim(sim)
        hs = rollout(policy, guidance.encoder, rec, theta, 3, detach_policy_input=True, greedy=greedy, prefixes=True)
        for t in range(3):
            grads = torch.autograd.grad(hs[t].sum(), rec.ys, allow_unused=True, retain_graph=True)
            reached = [g is not None and bool(g.abs().sum() > 0) for g in grads]
            assert reached == [s == t if greedy else s <= t for s in range(3)], (greedy, t, reached)


def test_greedy_needs_a_detached_policy_input():
    for own_encoder in (False, True):
        sim, _, guidance, policy = setup(own_encoder=own_encoder)
        theta = sim.sample_prior(6, "cpu")
        with pytest.raises(ValueError, match="greedy"):
            rollout(policy, guidance.encoder, sim, theta, 2, greedy=True)
        rec = RecordingSim(sim)
        hs = rollout(policy, guidance.encoder, rec, theta, 3, detach_policy_input=True, greedy=True, prefixes=True)
        grads = torch.autograd.grad(hs[2].sum(), rec.ys, allow_unused=True)  # zero, not None, through the stack
        assert [g is not None and bool(g.abs().sum() > 0) for g in grads] == [False, False, True]


def test_detached_input_of_an_own_encoder_cuts_the_design_chain_but_trains_the_encoder():
    sim, _, guidance, policy = setup(own_encoder=True)
    theta = sim.sample_prior(6, "cpu")
    for detach in (False, True):
        rec = RecordingSim(sim)
        history, designs, _ = rollout(policy, guidance.encoder, rec, theta, 3, detach_policy_input=detach,
                                      return_data=True)
        grads = torch.autograd.grad(designs[:, 2].sum(), rec.ys[:2], allow_unused=True, retain_graph=True)
        assert all((g is None) == detach for g in grads)  # design 3 reads observations 1 and 2
        policy.zero_grad()
        history.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.encoder.parameters())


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
    unweighted = (sq - 2 * (w * r).sum(-1, keepdim=True)).mean()  # E||r - w||^2 - E||r||^2, no omega
    assert torch.allclose(j_bound_loss(guidance, prior, point, history, weighted=False), unweighted, atol=1e-5)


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
    loss = guidance.loss((theta, eps, y))
    torch.manual_seed(1)
    theta0 = torch.randn_like(theta)
    t = torch.rand(16, 1)
    lam, lam_sp = prior.lambda_t(t), prior.lambda_sp_t(t)
    x = t * theta + lam * theta0
    u = theta + lam_sp / lam * theta0
    v_prior, _ = prior(x, t[:, 0])
    w = guidance(x, t[:, 0], encoder(y, eps))
    assert torch.allclose(loss, ((u - v_prior - w) ** 2).mean(), atol=1e-6)


def weighted_guidance(**kw):
    torch.manual_seed(0)
    sim = LocationFinding()
    prior = PriorFlowModel(sim.dim, hidden_dims=[8])
    encoder = HistoryEncoder(sim.y_dim, sim.eps_dim, hidden_dims=[8], embed_dim=4)
    guidance = LikelihoodGuidanceModel(prior, encoder, hidden_dims=[8], **kw)
    theta, eps, y = sim.sample_joint(16, 3)
    return prior, guidance, theta, torch.randn_like(theta), encoder(y, eps), (theta, eps, y)


def residual_and_w(prior, guidance, theta, theta0, t, history):
    t_ = t[:, None]
    lam, lam_sp = prior.lambda_t(t_), prior.lambda_sp_t(t_)
    x = t_ * theta + lam * theta0
    v_prior, _ = prior(x, t)
    return theta + lam_sp / lam * theta0 - v_prior, guidance(x, t, history), lam**2 - lam_sp * t_


def test_guidance_loss_weights():
    """t_squared: t^2 |r - w|^2; t_over_c: min(t / c_t, cap) |r - w|^2."""
    t = torch.linspace(0.05, 0.99, 16)
    for kw, weight in [
        ({"loss_weight": "t_squared"}, lambda c: t[:, None] ** 2),
        ({"loss_weight": "t_over_c"}, lambda c: t[:, None] / c),
        ({"loss_weight": "t_over_c", "weight_cap": 5.0}, lambda c: (t[:, None] / c).clamp(max=5.0)),
    ]:
        prior, guidance, theta, theta0, history, _ = weighted_guidance(**kw)
        r, w, c = residual_and_w(prior, guidance, theta, theta0, t, history)
        loss = guidance.residual_loss(theta, theta0, t, history)
        assert torch.allclose(loss, (weight(c) * (r - w) ** 2).mean(), atol=1e-6), kw


def test_expanded_t_over_c_has_the_gradients_of_t_over_c():
    _, guidance, theta, theta0, history, _ = weighted_guidance(loss_weight="t_over_c_expanded", parametrization="h")
    t = torch.linspace(0.05, 0.95, 16)
    grads = []
    for weight in ("t_over_c_expanded", "t_over_c"):
        guidance.loss_weight = weight
        guidance.zero_grad()
        guidance.residual_loss(theta, theta0, t, history.detach()).backward()
        grads.append(torch.cat([p.grad.flatten() for p in guidance.net.parameters()]))
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_invalid_loss_weight_settings_raise():
    import pytest

    with pytest.raises(ValueError, match="parametrization 'h'"):
        weighted_guidance(loss_weight="t_over_c_expanded")
    with pytest.raises(ValueError, match="no weight_cap"):
        weighted_guidance(loss_weight="t_over_c_expanded", parametrization="h", weight_cap=2.0)
    with pytest.raises(ValueError, match="unknown loss_weight"):
        weighted_guidance(loss_weight="t")


def test_flow_times_put_one_flow_time_per_slice_for_each_history():
    K = 4
    _, guidance, theta, _, history, batch = weighted_guidance(flow_times=K)
    seen = {}

    def capture(theta1, theta0, t, h):
        seen.update(theta1=theta1, t=t, h=h)
        return t.sum()

    guidance.residual_loss = capture
    guidance.loss(batch)
    t = seen["t"].view(16, K)
    assert (t >= torch.arange(K) / K).all() and (t < (torch.arange(K) + 1) / K).all()
    assert torch.equal(seen["theta1"], theta.repeat_interleave(K, 0))
    assert torch.allclose(seen["h"], history.repeat_interleave(K, 0))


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


def test_stratified_taus_put_one_flow_time_per_slice_for_each_sample():
    from flow_bed.pipeline.policy_loss import stratified_taus

    taus = stratified_taus(4, 64, tau_max=0.8)
    lo = 0.8 * torch.arange(4)[:, None] / 4
    assert taus.shape == (4, 64) and (taus >= lo).all() and (taus < lo + 0.2).all()
    assert taus.std(1).min() > 0  # the samples of a slice differ


def test_per_sample_flow_times_build_the_matching_path_points():
    sim, prior, guidance, policy = setup()
    theta = sim.sample_prior(6, "cpu")
    taus = torch.rand(2, 6)
    point = flow_time_point(prior, theta, taus)
    t = taus.reshape(-1, 1)
    assert torch.equal(point.tau, taus.reshape(-1))
    assert torch.allclose(point.x, t * theta.repeat(2, 1) + prior.lambda_t(t) * point.theta0)
    assert torch.allclose(point.taus(6), taus.mean(1))
    history = rollout(policy, guidance.encoder, sim, theta, 3)
    loss = j_bound_loss(guidance, prior, point, history)
    loss.backward()
    assert loss.isfinite() and all(p.grad is not None for p in policy.net.parameters())
    # shared flow times are the special case of equal per-sample ones
    torch.manual_seed(3)
    shared = flow_time_point(prior, theta, torch.tensor([0.3, 0.7]))
    torch.manual_seed(3)
    per_sample = flow_time_point(prior, theta, torch.tensor([[0.3], [0.7]]).expand(2, 6))
    assert torch.equal(shared.x, per_sample.x) and torch.equal(shared.tau, per_sample.tau)
