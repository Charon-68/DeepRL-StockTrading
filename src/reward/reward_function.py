import numpy as np


def compute_reward(
    begin_total_asset: float,
    end_total_asset: float,
    asset_memory: list,
    step_transaction_cost: float,
    lambda_volatility: float = 0.01,
    mu_transaction: float = 0.01,
    window: int = 20,
    reward_scaling: float = 1.0,
) -> float:
    """
    Risk-aware reward for one trading day.

        reward = scaling * (profit - lambda * volatility - mu * transaction cost)

    All three terms are amounts of money. Rolling volatility is the standard deviation
    of the last `window` daily returns, multiplied by the portfolio value: roughly how
    much the portfolio moves on a normal day. Left as a plain ratio (about 0.01) it would
    vanish next to a daily profit in the thousands.
    """
    profit = end_total_asset - begin_total_asset

    volatility = 0.0
    if len(asset_memory) >= window + 1:
        values = np.asarray(asset_memory[-(window + 1):], dtype=float)
        returns = np.diff(values) / values[:-1]
        volatility = np.std(returns) * begin_total_asset

    reward = profit - lambda_volatility * volatility - mu_transaction * step_transaction_cost
    return float(reward * reward_scaling)
