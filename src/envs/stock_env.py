import gymnasium as gym
import pandas as pd

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

from configs.config import (
    INITIAL_CASH,
    HMAX,
    BUY_COST_PCT,
    SELL_COST_PCT,
    REWARD_SCALING,
    TECHNICAL_INDICATORS,
    TRAIN_START_DATE,
    TRAIN_END_DATE,
    TEST_START_DATE,
    TEST_END_DATE,
    VOLATILITY_WINDOW,
    LAMBDA_VOLATILITY,
    MU_TRANSACTION,
)

from src.envs.discrete_wrapper import DiscreteActionWrapper
from src.envs.normalize_wrapper import NormalizeObservationWrapper
from src.reward.reward_function import compute_reward


# =============================================================================
# Reward Wrapper
# =============================================================================

class RiskAwareRewardWrapper(gym.Wrapper):
    """
    Sits on top of FinRL's StockTradingEnv and replaces its reward (profit only) with

        scaling * (profit - lambda * volatility - mu * transaction cost)

    See src/reward/reward_function.py for the formula.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._prev_cost: float = 0.0
        self.stock_dim = env.unwrapped.stock_dim

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_cost = 0.0  # cost resets to 0 on episode start
        return obs, info

    def step(self, action):
        inner = self.env.unwrapped
        days_before = len(inner.asset_memory)
        obs, _, terminated, truncated, info = self.env.step(action)

        # FinRL ends an episode with an extra step that trades nothing and stays on the
        # last day. Rewarding it would pay that day's profit twice.
        if len(inner.asset_memory) == days_before:
            return obs, 0.0, terminated, truncated, info

        # FinRL tracks cumulative cost, so subtract the previous total to get this step's cost.
        step_cost = inner.cost - self._prev_cost
        self._prev_cost = inner.cost

        reward = compute_reward(
            begin_total_asset=inner.asset_memory[-2],
            end_total_asset=inner.asset_memory[-1],
            asset_memory=inner.asset_memory,
            step_transaction_cost=step_cost,
            lambda_volatility=LAMBDA_VOLATILITY,
            mu_transaction=MU_TRANSACTION,
            window=VOLATILITY_WINDOW,
            reward_scaling=REWARD_SCALING,
        )
        return obs, reward, terminated, truncated, info


# =============================================================================
# Helpers
# =============================================================================

def _split_dataframe(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Filter df to date range and re-index for FinRL."""
    mask = (df["date"] >= start) & (df["date"] <= end)
    split_df = (
        df[mask]
        .sort_values(["date", "tic"])
        .reset_index(drop=True)
    )
    split_df.index = pd.factorize(split_df["date"])[0]
    return split_df


def _build_env(df: pd.DataFrame) -> gym.Env:
    """Core FinRL env factory (no wrapper)."""
    stock_dim = len(df.tic.unique())

    state_space = (
        1
        + 2 * stock_dim
        + stock_dim * len(TECHNICAL_INDICATORS)
    )

    env = StockTradingEnv(
        df=df,
        stock_dim=stock_dim,
        hmax=HMAX,
        initial_amount=INITIAL_CASH,
        num_stock_shares=[0] * stock_dim,
        buy_cost_pct=[BUY_COST_PCT] * stock_dim,
        sell_cost_pct=[SELL_COST_PCT] * stock_dim,
        reward_scaling=REWARD_SCALING,
        state_space=state_space,
        action_space=stock_dim,
        tech_indicator_list=TECHNICAL_INDICATORS,
        turbulence_threshold=None,
        risk_indicator_col="turbulence",
        make_plots=False,
        print_verbosity=10**9,  # FinRL prints a summary per episode; ours is in evaluation
    )

    return env


def _create_split_env(
    df: pd.DataFrame, start: str, end: str, label: str, discrete: bool, normalize_obs: bool
) -> gym.Env:
    """FinRL env for one date range, with the project's wrappers on top."""
    split_df = _split_dataframe(df, start, end)
    env = RiskAwareRewardWrapper(_build_env(split_df))
    if normalize_obs:
        env = NormalizeObservationWrapper(env, TECHNICAL_INDICATORS)
    if discrete:
        env = DiscreteActionWrapper(env)
    print(
        f"  {label} env: {split_df['date'].min()} → {split_df['date'].max()}"
        f" ({split_df.index.max() + 1} trading days)"
    )
    return env


# =============================================================================
# Public API
# =============================================================================

def create_stock_env(df: pd.DataFrame) -> gym.Env:
    """FinRL's own environment over the full df, with no wrappers (scripts/test_environment.py)."""
    return _build_env(df)


def create_train_env(df: pd.DataFrame, normalize_obs: bool = True) -> gym.Env:
    """2014–2021 training environment, continuous actions."""
    return _create_split_env(
        df, TRAIN_START_DATE, TRAIN_END_DATE, "Train", False, normalize_obs
    )


def create_test_env(df: pd.DataFrame, normalize_obs: bool = True) -> gym.Env:
    """2022–2025 test environment, continuous actions."""
    return _create_split_env(df, TEST_START_DATE, TEST_END_DATE, "Test", False, normalize_obs)


def create_train_env_discrete(df: pd.DataFrame, normalize_obs: bool = True) -> gym.Env:
    """2014–2021 training environment, discrete actions for DQN."""
    return _create_split_env(df, TRAIN_START_DATE, TRAIN_END_DATE, "Train", True, normalize_obs)


def create_test_env_discrete(df: pd.DataFrame, normalize_obs: bool = True) -> gym.Env:
    """2022–2025 test environment, discrete actions for DQN."""
    return _create_split_env(df, TEST_START_DATE, TEST_END_DATE, "Test", True, normalize_obs)
