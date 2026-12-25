import numpy as np
import pytest

from configs.config import INITIAL_CASH, LAMBDA_VOLATILITY, MU_TRANSACTION, REWARD_SCALING
from src.envs.stock_env import create_test_env, create_test_env_discrete, create_train_env

STOCKS = 10


def finish(env, action):
    """Step with one fixed action until the episode ends; return every reward."""
    rewards, done = [], False
    while not done:
        _, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return rewards


def test_train_and_test_periods_do_not_overlap(processed):
    train = create_train_env(processed).unwrapped.df["date"]
    test = create_test_env(processed).unwrapped.df["date"]
    assert train.max() < test.min()


def test_step_reward_is_scaled(short_test_period):
    env = create_test_env(short_test_period)
    env.reset()
    env.step(np.ones(STOCKS, dtype=np.float32))
    _, reward, *_ = env.step(np.zeros(STOCKS, dtype=np.float32))
    assets = env.unwrapped.asset_memory
    assert reward == pytest.approx((assets[-1] - assets[-2]) * REWARD_SCALING, rel=1e-6)


def test_buying_and_selling_by_hand(short_test_period):
    """100 shares of one stock, bought on day 0 and sold on day 1, with 0.1% cost each time."""
    env = create_test_env(short_test_period)
    env.reset()
    stock = 2
    day0, day1 = (env.unwrapped.df.loc[day, "close"].to_numpy()[stock] for day in (0, 1))
    buy = np.zeros(STOCKS, dtype=np.float32)
    buy[stock] = 1.0

    obs, reward, *_ = env.step(buy)
    cost = 0.001 * 100 * day0
    profit = 100 * (day1 - day0) - cost
    value = INITIAL_CASH + profit
    assert env.unwrapped.asset_memory[-1] == pytest.approx(value)
    assert reward == pytest.approx((profit - MU_TRANSACTION * cost) * REWARD_SCALING)
    assert obs[0] == pytest.approx((INITIAL_CASH - 100 * day0 - cost) / value)  # cash
    assert obs[1 + stock] == pytest.approx(10 * (day1 / day0 - 1), rel=1e-4)  # price change
    assert obs[1 + STOCKS + stock] == pytest.approx(100 * day1 / value)  # holding

    obs, reward, *_ = env.step(-buy)
    cost = 0.001 * 100 * day1
    assert env.unwrapped.asset_memory[-1] == pytest.approx(value - cost)
    assert reward == pytest.approx(-(1 + MU_TRANSACTION) * cost * REWARD_SCALING)
    assert not obs[1 + STOCKS : 1 + 2 * STOCKS].any()


def test_a_shaky_portfolio_is_penalised(short_test_period):
    env = create_test_env(short_test_period)
    env.reset()
    env.step(np.ones(STOCKS, dtype=np.float32))
    for _ in range(25):
        _, reward, *_ = env.step(np.zeros(STOCKS, dtype=np.float32))
    assets = np.array(env.unwrapped.asset_memory[-21:])
    risk = np.std(np.diff(assets) / assets[:-1]) * assets[-2]
    profit = assets[-1] - assets[-2]
    assert risk > 0
    assert reward == pytest.approx((profit - LAMBDA_VOLATILITY * risk) * REWARD_SCALING)


def test_a_new_episode_forgets_the_last_price(short_test_period):
    env = create_test_env(short_test_period)
    first, _ = env.reset()
    for _ in range(5):
        env.step(np.ones(STOCKS, dtype=np.float32))
    assert np.array_equal(env.reset()[0], first)


def test_last_day_is_rewarded_once(short_test_period):
    """FinRL's terminal step does not advance a day, so it must not pay the last day again."""
    env = create_test_env(short_test_period)
    env.reset()
    env.step(np.ones(STOCKS, dtype=np.float32))
    assert finish(env, np.zeros(STOCKS, dtype=np.float32))[-1] == 0.0


def test_observations_are_small_enough_for_a_neural_network(processed):
    env = create_test_env(processed)
    obs, _ = env.reset()
    seen = [obs]
    rng, done = np.random.default_rng(0), False
    while not done:
        obs, _, terminated, truncated, _ = env.step(rng.uniform(-1, 1, STOCKS).astype(np.float32))
        seen.append(obs)
        done = terminated or truncated
    seen = np.asarray(seen)
    assert seen.shape[1] == 101
    assert np.isfinite(seen).all()
    assert np.abs(seen).max() <= 10.0


def test_normalised_observation_starts_fully_in_cash(short_test_period):
    obs, _ = create_test_env(short_test_period).reset()
    assert obs[0] == pytest.approx(1.0)
    assert np.allclose(obs[1 + STOCKS : 1 + 2 * STOCKS], 0.0)


def test_normalised_observation_does_not_depend_on_the_price_level(short_test_period):
    """The same market quoted at 10x the price must look the same to the agent."""
    price_like = ["open", "high", "low", "close", "macd", "boll_ub", "boll_lb",
                  "close_30_sma", "close_60_sma"]
    scaled = short_test_period.copy()
    scaled[price_like] *= 10
    first, second = create_test_env(short_test_period), create_test_env(scaled)
    first.reset(), second.reset()
    hold = np.zeros(STOCKS, dtype=np.float32)
    assert np.allclose(first.step(hold)[0], second.step(hold)[0], atol=1e-5)


def test_raw_observations_are_still_available(short_test_period):
    obs, _ = create_test_env(short_test_period, normalize_obs=False).reset()
    assert obs[0] == INITIAL_CASH


@pytest.mark.parametrize(
    ("action", "stock", "expected"), [(0, 0, 1.0), (9, 9, 1.0), (10, 0, -1.0), (19, 9, -1.0)]
)
def test_discrete_action_trades_one_stock(short_test_period, action, stock, expected):
    vector = create_test_env_discrete(short_test_period).action(action)
    assert vector[stock] == expected
    assert np.count_nonzero(vector) == 1


def test_last_discrete_action_holds(short_test_period):
    env = create_test_env_discrete(short_test_period)
    assert env.action_space.n == 21
    assert not env.action(20).any()
