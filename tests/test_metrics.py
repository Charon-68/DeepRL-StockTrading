import numpy as np
import pytest

from src.evaluation.metrics import compute_metrics


def test_one_year_of_returns_annualises_to_itself():
    values = 100 * 1.10 ** (np.arange(253) / 252)
    metrics = compute_metrics(values)
    assert metrics["Total Return"] == pytest.approx(0.10)
    assert metrics["CAGR"] == pytest.approx(0.10)


def test_sharpe_and_win_rate_by_hand():
    returns = np.array([0.01, 0.05, -0.01, 0.03])  # mean 0.02, standard deviation 0.0224
    metrics = compute_metrics(100 * np.cumprod(np.r_[1, 1 + returns]))
    assert metrics["Sharpe"] == pytest.approx(0.02 / 0.0005**0.5 * 252**0.5)
    assert metrics["Win Rate"] == pytest.approx(0.75)


def test_max_drawdown_is_measured_from_the_running_peak():
    assert compute_metrics([100, 120, 90, 130])["Max Drawdown"] == pytest.approx(0.25)


def test_calmar_is_cagr_over_max_drawdown():
    metrics = compute_metrics([100, 120, 90, 130])
    assert metrics["Calmar"] == pytest.approx(metrics["CAGR"] / 0.25)


def test_sortino_only_punishes_losses():
    returns = np.array([0.01, 0.05, -0.01, 0.03])
    values = 100 * np.cumprod(np.r_[1, 1 + returns])
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2))
    metrics = compute_metrics(values)
    assert metrics["Sortino"] == pytest.approx(returns.mean() / downside * np.sqrt(252))
    assert metrics["Sortino"] > metrics["Sharpe"]


def test_volatility_is_annualised():
    values = 100 * np.cumprod(np.r_[1, np.tile([1.01, 0.99], 50)])
    assert compute_metrics(values)["Volatility"] == pytest.approx(0.01 * np.sqrt(252), rel=1e-3)


def test_flat_portfolio_gives_zeros_instead_of_dividing_by_zero():
    metrics = compute_metrics([100.0] * 10)
    assert all(value == 0 for value in metrics.values())
