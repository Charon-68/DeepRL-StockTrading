import numpy as np
import pytest

from configs.config import INITIAL_CASH
from src.envs.stock_env import create_test_env
from src.evaluation.backtest import run_backtest
from src.strategies.buy_and_hold import run_buy_and_hold
from src.strategies.moving_average import run_ma_strategy


class HoldModel:
    """Stands in for an SB3 model: never trades."""

    def predict(self, obs, deterministic=True):
        return np.zeros(10, dtype=np.float32), None


def test_backtest_has_one_value_per_trading_day(short_test_period):
    assert len(run_backtest(HoldModel(), create_test_env(short_test_period))) == 60


def test_buy_and_hold_has_one_value_per_trading_day(short_test_period):
    assert len(run_buy_and_hold(create_test_env(short_test_period))) == 60


def test_buy_and_hold_splits_the_cash_equally(short_test_period):
    env = create_test_env(short_test_period)
    run_buy_and_hold(env)
    inner = env.unwrapped
    first_close = inner.df.loc[0, "close"].to_numpy()
    spent = np.asarray(inner.state[11:21], dtype=float) * first_close
    # Whole shares only, so each position can fall short by a share or two.
    assert np.allclose(spent, INITIAL_CASH / 10, rtol=0.08)


def test_moving_average_trades_on_signals_from_the_current_day(short_test_period):
    """First trades must follow January 2022 prices, not the start of the data in 2014."""
    env = create_test_env(short_test_period)
    run_ma_strategy(env, short_test_period, window=20)

    first_day = env.unwrapped.df.loc[0]
    expected = []
    for tic, close in zip(first_day["tic"], first_day["close"], strict=True):
        history = short_test_period[
            (short_test_period["tic"] == tic) & (short_test_period["date"] <= "2022-01-03")
        ]
        expected.append(close > history["close"].tail(20).mean())

    shares = np.asarray(env.unwrapped.actions_memory[0], dtype=float)
    close = first_day["close"].to_numpy()
    cash_left = INITIAL_CASH - (shares * close * 1.001).sum()
    for wanted, bought, price in zip(expected, shares, close, strict=True):
        if wanted:  # filled in full, or the cash ran out first
            assert bought == 100 or cash_left < price * 1.001
        else:
            assert bought <= 0


def test_moving_average_ignores_future_prices(short_test_period):
    """Changing the last day must not change any trade made before it."""
    tampered = short_test_period.copy()
    last = tampered["date"] == tampered["date"].max()
    tampered.loc[last, "close"] *= 5
    first, second = create_test_env(short_test_period), create_test_env(tampered)
    run_ma_strategy(first, short_test_period)
    run_ma_strategy(second, tampered)
    assert np.array_equal(first.unwrapped.actions_memory, second.unwrapped.actions_memory)


def test_moving_average_needs_a_full_window(short_test_period):
    only_test_days = short_test_period[short_test_period["date"] >= "2022-01-01"]
    env = create_test_env(only_test_days)
    run_ma_strategy(env, only_test_days, window=20)
    assert not np.any(env.unwrapped.actions_memory[:19])
    assert np.any(env.unwrapped.actions_memory[19])


@pytest.mark.parametrize("strategy", ["hold", "ma"])
def test_strategies_never_overdraw_cash(short_test_period, strategy):
    env = create_test_env(short_test_period)
    if strategy == "hold":
        run_buy_and_hold(env)
    else:
        run_ma_strategy(env, short_test_period)
    assert env.unwrapped.state[0] >= 0
