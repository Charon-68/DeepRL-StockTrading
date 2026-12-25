"""Smoke tests: every documented training command exists and every agent can learn, save and load."""

import importlib

import numpy as np
import pytest

from configs import config
from src.agents.ddpg_agent import DDPGAgent
from src.agents.dqn_agent import DQNAgent
from src.agents.ppo_agent import PPOAgent
from src.agents.sac_agent import SACAgent
from src.envs.stock_env import create_test_env, create_test_env_discrete


@pytest.fixture(autouse=True)
def write_to_tmp(monkeypatch, tmp_path):
    """Keep checkpoints and logs out of the repo."""
    for name, module in {
        "MODELS_DIR_DDPG": "ddpg_agent", "MODELS_DIR_DQN": "dqn_agent",
        "MODELS_DIR": "ppo_agent", "MODELS_DIR_SAC": "sac_agent",
    }.items():
        agent = importlib.import_module(f"src.agents.{module}")
        monkeypatch.setattr(agent, name, tmp_path / "models")
        monkeypatch.setattr(agent, "LOGS_DIR", tmp_path / "logs")


@pytest.mark.parametrize("algo", ["dqn", "ddpg", "ppo", "sac"])
def test_training_command_exists(algo):
    assert callable(importlib.import_module(f"scripts.train_{algo}").main)


def test_ddpg_explores_with_action_noise(short_test_period):
    agent = DDPGAgent(create_test_env(short_test_period))
    assert agent.model.action_noise is not None
    assert np.allclose(agent.model.action_noise._sigma, config.DDPG_ACTION_NOISE_SIGMA)


@pytest.mark.parametrize(
    ("agent_class", "make_env"),
    [
        (DQNAgent, create_test_env_discrete),
        (DDPGAgent, create_test_env),
        (PPOAgent, create_test_env),
        (SACAgent, create_test_env),
    ],
)
def test_agent_trains_saves_and_loads(short_test_period, agent_class, make_env):
    env = make_env(short_test_period)
    agent = agent_class(env, run_name="smoke", seed=0)
    agent.train(total_timesteps=64)
    path = agent.save()
    obs, _ = env.reset()
    before = agent.predict(obs)
    agent.load(path)
    assert np.allclose(before, agent.predict(obs))
