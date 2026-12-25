import pytest

from scripts.benchmark import run_agent, run_baselines, summarise


def test_agent_run_is_reproducible_from_its_seed(short_test_period, tmp_path):
    first, second = (
        run_agent(short_test_period, "dqn", seed=3, timesteps=64, work_dir=tmp_path / str(i))
        for i in range(2)
    )
    assert first["portfolio"] == second["portfolio"]
    assert len(first["portfolio"]) == len(first["dates"]) == 60
    assert first["timesteps"] == 64


def test_baselines_cover_the_same_days_as_the_agents(short_test_period):
    runs = run_baselines(short_test_period)
    assert [run["strategy"] for run in runs] == ["Buy & Hold", "Moving Average"]
    assert all(len(run["dates"]) == 60 for run in runs)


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
    assert table.loc["Buy & Hold", ("Sharpe", "std")] == 0.0


def test_zero_timesteps_gives_an_untrained_control(short_test_period, tmp_path):
    run = run_agent(short_test_period, "ddpg", seed=0, timesteps=0, work_dir=tmp_path)
    assert run["strategy"] == "DDPG (untrained)"
    assert len(run["portfolio"]) == 60
