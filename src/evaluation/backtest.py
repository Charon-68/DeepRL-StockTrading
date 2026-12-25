from collections.abc import Callable

import gymnasium as gym
import numpy as np


def run_episode(env: gym.Env, choose_action: Callable) -> np.ndarray:
    """
    Play one full episode and return the portfolio value for each trading day.

    `choose_action(obs)` picks the action. Agents and baselines all go through this
    function, so they face the same prices, costs and trade limits.
    """
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(choose_action(obs))
        done = terminated or truncated
    return np.asarray(env.unwrapped.asset_memory, dtype=float)


def run_backtest(model, env: gym.Env) -> np.ndarray:
    """Portfolio value per trading day for a trained Stable-Baselines3 model."""
    return run_episode(env, lambda obs: model.predict(obs, deterministic=True)[0])
