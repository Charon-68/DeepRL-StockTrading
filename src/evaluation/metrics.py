import numpy as np

# The usual convention. The Indian test years have 245 to 248 trading days, so yearly
# figures come out about 1 to 2% too high, for every strategy alike.
TRADING_DAYS = 252


def compute_metrics(portfolio_values) -> dict[str, float]:
    """
    Performance summary for a series of daily portfolio values.

    Ratios assume a risk-free rate of 0. Max drawdown is reported as a positive number.
    Any ratio with a zero denominator is reported as 0.
    """
    values = np.asarray(portfolio_values, dtype=float)
    returns = np.diff(values) / values[:-1]
    years = len(returns) / TRADING_DAYS

    total_return = values[-1] / values[0] - 1
    cagr = (values[-1] / values[0]) ** (1 / years) - 1

    running_max = np.maximum.accumulate(values)
    max_drawdown = float(np.max(1 - values / running_max))

    mean, std = returns.mean(), returns.std()
    downside = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator > 0 else 0.0

    metrics = {
        "Total Return": total_return,
        "CAGR": cagr,
        "Volatility": std * np.sqrt(TRADING_DAYS),
        "Sharpe": ratio(mean, std) * np.sqrt(TRADING_DAYS),
        "Sortino": ratio(mean, downside) * np.sqrt(TRADING_DAYS),
        "Max Drawdown": max_drawdown,
        "Calmar": ratio(cagr, max_drawdown),
        "Win Rate": np.mean(returns > 0),
    }
    return {name: float(value) for name, value in metrics.items()}
