"""Covariance metric signs, affine invariance, and common-base ODE sampling."""

import runpy
from pathlib import Path

import pytest
import torch

from flow_bed.models import PosteriorSampler, PriorFlowModel


@pytest.fixture(scope="module")
def functions():
    root = Path(__file__).resolve().parents[1]
    return runpy.run_path(str(root / "runs/scripts/evaluation/pde_covariance_designs.py"))


def test_covariance_score_matches_exact_affine_contraction(functions):
    torch.manual_seed(7)
    base = torch.randn(1024, 4, dtype=torch.float64)
    scales = torch.tensor([0.2, 0.4, 0.7, 0.9], dtype=torch.float64)
    logdet = functions["covariance_logdet"]
    score = 0.5 * (logdet(base) - logdet(base * scales))
    torch.testing.assert_close(score, -scales.log().sum())
    transform = torch.randn(4, 4, dtype=torch.float64) + 3 * torch.eye(4, dtype=torch.float64)
    shifted_prior = base @ transform + 10
    shifted_posterior = (base * scales) @ transform + 10
    torch.testing.assert_close(0.5 * (logdet(shifted_prior) - logdet(shifted_posterior)), score)


def test_covariance_rejects_singular_estimates_and_counts_strict_wins(functions):
    with pytest.raises(ValueError, match="more draws"):
        functions["covariance_logdet"](torch.ones(4, 4))
    with pytest.raises(ValueError, match="singular"):
        functions["covariance_logdet"](torch.ones(128, 4))
    scores = torch.tensor([[3.0, 1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(
        functions["random_win_rates"](scores), torch.tensor([50.0, 100.0], dtype=torch.float64)
    )


def test_rmse_summary_uses_lower_errors_and_pools_squared_errors(functions):
    mse = torch.tensor(
        [[4.0, 1.0, 4.0, 9.0, 16.0], [1.0, 4.0, 9.0, 16.0, 25.0]], dtype=torch.float64
    )
    result = functions["summarize_rmse"](mse)
    assert [r["win_rate_percent"] for r in result["results"]] == [50.0, 100.0]
    assert result["results"][0]["learned_rmse"] == 2.0
    assert result["results"][0]["random_median_rmse"] == 2.5
    assert result["random_designs_beaten_total"] == 6
    assert result["overall_win_rate_percent"] == 75.0
    assert result["learned_pooled_rmse"] == pytest.approx((2.5) ** 0.5)
    assert result["random_pooled_rmse"] == pytest.approx((mse[:, 1:].mean().item()) ** 0.5)


def test_common_base_sampler_uses_actual_conditional_flow(functions):
    class LinearGuidance(torch.nn.Module):
        def forward(self, x, t, history):
            return history[:, :1] * x

    prior = PriorFlowModel(2, hidden_dims=[4]).double()
    for parameter in prior.parameters():
        torch.nn.init.zeros_(parameter)
    sampler = PosteriorSampler(prior, LinearGuidance(), solver="rk4", n_steps=32).double()
    base = torch.randn(128, 2, dtype=torch.float64)
    history = torch.tensor([[0.0], [-0.2], [0.3]], dtype=torch.float64)
    draws = functions["sample_common_base"](sampler, base, history)
    expected = history.exp()[:, :, None] * base[None]
    torch.testing.assert_close(draws, expected, atol=1e-8, rtol=1e-8)
    prior_logdet = functions["covariance_logdet"](base)
    scores = 0.5 * (prior_logdet - functions["covariance_logdet"](draws))
    # The ODE solver contributes small numerical error before covariance estimation.
    torch.testing.assert_close(scores, -2 * history[:, 0], atol=1e-7, rtol=1e-7)
