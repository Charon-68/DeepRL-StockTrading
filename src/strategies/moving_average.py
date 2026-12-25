import numpy as np
import pandas as pd

from src.evaluation.backtest import run_episode


def run_ma_strategy(env, df: pd.DataFrame, window: int = 20) -> np.ndarray:
    """
    Moving-average trend following.

    Each day, buy a stock if it closes above its `window`-day average and sell it if it
    closes below. `df` may start before the environment's first day; that history only
    warms up the averages. Stocks without a full window are left alone.

    Returns the portfolio value per trading day.
    """
    close = df.pivot(index="date", columns="tic", values="close")
    signals = np.sign(close - close.rolling(window).mean()).fillna(0.0)
    inner = env.unwrapped
    signals = signals[list(inner.df.loc[0, "tic"])]  # same stock order as the env

    return run_episode(env, lambda _obs: signals.loc[inner.date_memory[-1]].to_numpy())
