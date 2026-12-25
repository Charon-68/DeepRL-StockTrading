import pandas as pd
import pytest

from scripts import evaluate
from src.agents import dqn_agent
from src.agents.dqn_agent import DQNAgent
from src.envs.stock_env import create_train_env_discrete


@pytest.fixture
def sandbox(monkeypatch, tmp_path, short_test_period):
    data = tmp_path / "processed.csv"
    short_test_period.to_csv(data, index=False)
    monkeypatch.setattr(evaluate, "PROCESSED_DATA_PATH", data)
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setitem(evaluate.MODELS, "DQN", tmp_path / "models" / "dqn_run_1_final.zip")
    monkeypatch.setitem(evaluate.MODELS, "DDPG", tmp_path / "models" / "ddpg_run_1_final.zip")
    monkeypatch.setattr(dqn_agent, "MODELS_DIR_DQN", tmp_path / "models")
    monkeypatch.setattr(dqn_agent, "LOGS_DIR", tmp_path / "logs")
    return tmp_path


def test_missing_models_are_skipped_with_the_command_to_run(sandbox, capsys):
    evaluate.main([])
    assert "python -m scripts.train_ddpg" in capsys.readouterr().out
    table = pd.read_csv(sandbox / "results" / "evaluation_metrics.csv", index_col=0)
    assert list(table.index) == ["Buy & Hold", "Moving Average"]


def test_model_trained_on_the_raw_state_needs_the_matching_option(sandbox, short_test_period):
    DQNAgent(create_train_env_discrete(short_test_period, normalize_obs=False), seed=0).save()
    with pytest.raises(ValueError, match="--raw-obs"):
        evaluate.main([])
    evaluate.main(["--raw-obs"])
    table = pd.read_csv(sandbox / "results" / "evaluation_metrics.csv", index_col=0)
    assert "DQN" in table.index


def test_trained_model_is_evaluated_and_plotted(sandbox, short_test_period):
    DQNAgent(create_train_env_discrete(short_test_period), seed=0).save()
    evaluate.main([])
    table = pd.read_csv(sandbox / "results" / "evaluation_metrics.csv", index_col=0)
    assert list(table.index) == ["DQN", "Buy & Hold", "Moving Average"]
    assert {"Sharpe", "Sortino", "Calmar", "Max Drawdown"} <= set(table.columns)
    for figure in ("equity_curve", "drawdown", "sharpe_bar", "return_bar"):
        assert (sandbox / "results" / "figures" / f"{figure}.png").stat().st_size > 0
