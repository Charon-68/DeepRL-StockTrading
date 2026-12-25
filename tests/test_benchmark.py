import numpy as np
import pandas as pd
import pytest

from scripts.benchmark import run_agent, run_baselines, summarise
from src.envs.stock_env import create_test_env
from src.strategies.buy_and_hold import run_buy_and_hold


# Both agents start to learn after 1,000 steps. DQN learns only every fourth step.
@pytest.mark.parametrize(("algo", "steps"), [("dqn", 4_000), ("ddpg", 1_300)])
def test_training_depends_on_the_seed_and_changes_the_agent(short_test_period, algo, steps):
    first, again, untrained, other_seed = (
        run_agent(short_test_period, algo, seed=seed, timesteps=length)
        for seed, length in ((3, steps), (3, steps), (3, 0), (4, 0))
    )
    assert first["portfolio"] == again["portfolio"]
    assert first["portfolio"] != untrained["portfolio"]
    assert untrained["portfolio"] != other_seed["portfolio"]
    assert len(first["portfolio"]) == len(first["dates"]) == 60
    assert first["timesteps"] == steps


def test_raw_state_agents_are_also_tested_on_the_raw_state(short_test_period):
    # run_backtest refuses a model that was trained on other observations.
    run = run_agent(short_test_period, "ddpg", seed=0, timesteps=0, normalize_obs=False)
    assert run["strategy"] == "DDPG (raw state) (untrained)"


def test_baselines_cover_the_same_days_as_the_agents(short_test_period):
    runs = run_baselines(short_test_period)
    assert [run["strategy"] for run in runs] == ["Buy & Hold", "Moving Average"]
    assert all(len(run["dates"]) == 60 for run in runs)
    held = run_buy_and_hold(create_test_env(short_test_period))
    assert np.allclose(runs[0]["portfolio"], held, atol=0.01)
    assert runs[0]["portfolio"] != runs[1]["portfolio"]


def test_summary_reports_mean_and_spread_over_seeds():
    runs = [
        {"strategy": "DQN", "metrics": {"Sharpe": 1.0}},
        {"strategy": "DQN", "metrics": {"Sharpe": 3.0}},
        {"strategy": "Buy & Hold", "metrics": {"Sharpe": 0.5}},
    ]
    table = summarise(runs)
    assert table.loc["DQN", ("Sharpe", "mean")] == pytest.approx(2.0)
    assert table.loc["DQN", ("Sharpe", "std")] == pytest.approx(2**0.5)
    assert table.loc["DQN", ("Runs", "")] == 2
    assert pd.isna(table.loc["Buy & Hold", ("Sharpe", "std")])  # one run has no spread


def test_zero_timesteps_gives_an_untrained_control(short_test_period, tmp_path):
    run = run_agent(short_test_period, "ddpg", seed=0, timesteps=0, work_dir=tmp_path)
    assert run["strategy"] == "DDPG (untrained)"
    assert len(run["portfolio"]) == 60
