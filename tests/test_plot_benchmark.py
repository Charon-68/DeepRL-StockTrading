import json

import pandas as pd
import pytest

from scripts import plot_benchmark
from scripts.plot_benchmark import load_runs, runs_table


def _run(strategy, total_return, **extra):
    return {"strategy": strategy, "metrics": {"Total Return": total_return}, "portfolio": [1, 2],
            "dates": ["2022-01-03", "2022-01-04"], **extra}


def test_runs_from_several_benchmarks_become_one_table(tmp_path):
    # Every benchmark folder repeats the baselines. They must be counted once.
    for folder, seed in (("trained", 0), ("untrained", 1)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "baselines.json").write_text(json.dumps([_run("Buy & Hold", 0.5)]))
        (tmp_path / folder / f"dqn-{seed}.json").write_text(
            json.dumps(_run("DQN", 0.1 * seed, seed=seed, timesteps=100))
        )

    table = runs_table(load_runs(tmp_path))

    assert list(table["strategy"]) == ["Buy & Hold", "DQN", "DQN"]
    assert list(table["Total Return"]) == [0.5, 0.0, 0.1]
    assert pd.isna(table["seed"][0])


def _save_runs(folder, **runs):
    folder.mkdir()
    for name, run in runs.items():
        (folder / f"{name}.json").write_text(json.dumps(run))


def test_a_copied_run_is_counted_once(tmp_path):
    run = _run("DQN", 0.1, seed=0, timesteps=100)
    _save_runs(tmp_path / "runs", first=run, copy=run)
    assert len(load_runs(tmp_path)) == 1


def test_two_different_results_for_one_seed_are_an_error(tmp_path):
    _save_runs(tmp_path / "runs", old=_run("DQN", 0.1, seed=0, timesteps=100),
               new=_run("DQN", 0.2, seed=0, timesteps=100) | {"portfolio": [1, 3]})
    with pytest.raises(SystemExit, match="DQN seed 0"):
        load_runs(tmp_path)


def test_a_quick_check_is_not_mixed_with_full_runs(tmp_path):
    _save_runs(tmp_path / "runs", quick=_run("DQN", 0.1, seed=0, timesteps=2_000),
               full=_run("DQN", 0.5, seed=0, timesteps=100_000))
    with pytest.raises(SystemExit, match="DQN.*2,000.*100,000"):
        load_runs(tmp_path)


def test_each_agent_is_drawn_in_its_own_panel(monkeypatch):
    figures = []
    monkeypatch.setattr(plot_benchmark, "_save", lambda figure, name, theme: figures.append(figure))
    runs = [_run("Buy & Hold", 0.5) | {"portfolio": [1e6, 9e6]},
            _run("DQN", 0.1, seed=0) | {"portfolio": [1e6, 2e6]},
            _run("DDPG", 0.2, seed=0) | {"portfolio": [1e6, 3e6]}]
    plot_benchmark.plot_equity(runs, "light")
    for axes, name, last in zip(figures[0].axes, ("DQN", "DDPG"), (2, 3), strict=True):
        lines = [line for line in axes.lines if len(line.get_ydata())]
        drawn = {line.get_color(): line.get_ydata()[-1] for line in lines}
        colors = plot_benchmark.THEMES["light"]
        assert axes.get_title(loc="left") == f"{name}, 1 seeds"
        assert drawn == {colors[name]: last, colors["ink"]: 9}
