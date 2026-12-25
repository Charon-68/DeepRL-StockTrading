import numpy as np

from src.evaluation.backtest import run_episode


def run_buy_and_hold(env) -> np.ndarray:
    """
    Split the starting cash equally between all stocks, buy, and never sell.

    The environment caps each trade at `hmax` shares, so cheaper stocks take several
    days to reach their target.

    Returns the portfolio value per trading day.
    """
    inner = env.unwrapped
    n = inner.stock_dim
    targets = None

    def buy_towards_target(_obs):
        nonlocal targets
        prices = np.asarray(inner.state[1 : 1 + n], dtype=float)
        held = np.asarray(inner.state[1 + n : 1 + 2 * n], dtype=float)
        if targets is None:
            budget = inner.initial_amount / n
            targets = np.floor(budget / (prices * (1 + np.asarray(inner.buy_cost_pct))))
        # The env truncates action * hmax to whole shares; +0.5 protects against float rounding.
        missing = np.clip(targets - held, 0, inner.hmax)
        action = np.where(missing > 0, (missing + 0.5) / inner.hmax, 0.0)
        return np.minimum(action, 1.0)

    return run_episode(env, buy_towards_target)
