import numpy as np
import pytest

from src.reward.reward_function import compute_reward


def volatile_portfolio(daily_move=0.02, start=1_000_000.0, days=21):
    """Alternating up/down days that end exactly where they began."""
    values = [start]
    for day in range(days):
        values.append(start * (1 + daily_move) if day % 2 == 0 else start)
    return values


def reward(assets, cost=0.0, **kwargs):
    return compute_reward(assets[-2], assets[-1], assets, cost, **kwargs)


def test_volatility_penalty_is_measured_in_the_same_unit_as_profit():
    """A 2% daily swing on 1M must cost about lambda * 20,000, not lambda * 0.02."""
    assets = volatile_portfolio(daily_move=0.02)
    penalty = reward(assets, lambda_volatility=0.0) - reward(assets, lambda_volatility=1.0)
    assert penalty == pytest.approx(0.02 * 1_000_000, rel=0.05)


def test_no_volatility_penalty_before_the_window_is_full():
    assets = [100.0, 110.0, 90.0]
    assert reward(assets, lambda_volatility=5.0) == pytest.approx(-20.0)


def test_steady_growth_has_no_volatility_penalty():
    assets = list(1000.0 * 1.01 ** np.arange(30))
    assert reward(assets, lambda_volatility=10.0) == pytest.approx(assets[-1] - assets[-2])


def test_transaction_cost_lowers_reward():
    assets = [1000.0, 1000.0]
    assert reward(assets, cost=50.0, mu_transaction=0.1) == pytest.approx(-5.0)


def test_reward_scaling_applies_to_every_term():
    assets = volatile_portfolio()
    full = reward(assets, cost=500.0)
    assert reward(assets, cost=500.0, reward_scaling=1e-4) == pytest.approx(full * 1e-4)
