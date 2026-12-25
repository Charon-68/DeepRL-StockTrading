"""
Train DQN and DDPG with several random seeds and compare them with simple baselines.

One RL run says little: the same settings can win or lose depending on the seed. This
script trains each agent once per seed on 2014-2021, plays the 2022-2025 test period
once, and reports the mean and spread.

    python -m scripts.benchmark                          # 5 seeds, 100k steps each
    python -m scripts.benchmark --seeds 0 --timesteps 2000   # quick check, under a minute
    python -m scripts.benchmark --timesteps 0            # untrained networks, as a control
"""

import argparse
import contextlib
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from configs.config import BASE_DIR, INITIAL_CASH, PROCESSED_DATA_PATH
from src.agents import ddpg_agent, dqn_agent
from src.envs.stock_env import (
    create_test_env,
    create_test_env_discrete,
    create_train_env,
    create_train_env_discrete,
)
from src.evaluation.backtest import run_backtest
from src.evaluation.metrics import compute_metrics
from src.strategies.buy_and_hold import run_buy_and_hold
from src.strategies.moving_average import run_ma_strategy

DEFAULT_OUT = BASE_DIR / "results" / "benchmark"

AGENTS = {
    "dqn": (dqn_agent, "DQNAgent", "MODELS_DIR_DQN", create_train_env_discrete,
            create_test_env_discrete),
    "ddpg": (ddpg_agent, "DDPGAgent", "MODELS_DIR_DDPG", create_train_env, create_test_env),
}


def _result(strategy: str, env, portfolio: np.ndarray, **extra) -> dict:
    inner = env.unwrapped
    trades = np.abs(np.asarray(inner.actions_memory, dtype=float))
    return {
        "strategy": strategy,
        **extra,
        "metrics": compute_metrics(portfolio)
        | {
            "Costs Paid": float(inner.cost) / INITIAL_CASH,
            "Days Traded": float((trades.sum(axis=1) > 0).mean()),
        },
        "dates": list(inner.date_memory),
        "portfolio": [round(float(value), 2) for value in portfolio],
    }


def run_agent(
    df: pd.DataFrame, algo: str, seed: int, timesteps: int, normalize_obs: bool = True,
    work_dir: Path | None = None,
) -> dict:
    """Train one agent on the training split, then play the test split once."""
    module, class_name, models_dir, make_train_env, make_test_env = AGENTS[algo]
    torch.set_num_threads(1)  # these networks are tiny; more threads are slower

    with tempfile.TemporaryDirectory() as scratch:
        # Keep benchmark checkpoints apart from the ones written by scripts/train_*.py.
        out = Path(work_dir or scratch)
        setattr(module, models_dir, out / "models")
        module.LOGS_DIR = out / "logs"

        agent = getattr(module, class_name)(
            make_train_env(df, normalize_obs=normalize_obs), run_name=f"seed_{seed}", seed=seed
        )
        started = time.time()
        agent.train(total_timesteps=timesteps)
        seconds = time.time() - started

        env = make_test_env(df, normalize_obs=normalize_obs)
        portfolio = run_backtest(agent.model, env)

    label = algo.upper() + ("" if normalize_obs else " (raw state)")
    if timesteps == 0:
        label += " (untrained)"
    return _result(
        label, env, portfolio,
        seed=seed, timesteps=timesteps, train_seconds=round(seconds, 1),
    )


def run_baselines(df: pd.DataFrame) -> list[dict]:
    hold_env, ma_env = create_test_env(df), create_test_env(df)
    return [
        _result("Buy & Hold", hold_env, run_buy_and_hold(hold_env)),
        _result("Moving Average", ma_env, run_ma_strategy(ma_env, df)),
    ]


def summarise(runs: list[dict]) -> pd.DataFrame:
    """Mean and standard deviation of every metric per strategy. One run has no deviation."""
    rows = pd.DataFrame([{"Strategy": run["strategy"], **run["metrics"]} for run in runs])
    grouped = rows.groupby("Strategy", sort=False)
    table = grouped.agg(["mean", "std"])
    table.insert(0, ("Runs", ""), grouped.size())
    return table


def _worker(algo, seed, timesteps, normalize_obs, out: Path) -> Path:
    path = out / f"{algo}-{'norm' if normalize_obs else 'raw'}-{timesteps}-seed{seed}.json"
    log = path.with_suffix(".log")
    with open(log, "w") as handle, contextlib.redirect_stdout(handle), \
            contextlib.redirect_stderr(handle):
        result = run_agent(pd.read_csv(PROCESSED_DATA_PATH), algo, seed, timesteps, normalize_obs)
    path.write_text(json.dumps(result))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--algos", nargs="+", choices=list(AGENTS), default=list(AGENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--raw-obs", action="store_true", help="train on FinRL's raw state")
    parser.add_argument("--jobs", type=int, default=3, help="runs to train at the same time")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(None):
        runs = run_baselines(pd.read_csv(PROCESSED_DATA_PATH))
    (args.out / "baselines.json").write_text(json.dumps(runs))

    jobs = [(algo, seed) for algo in args.algos for seed in args.seeds]
    print(f"Training {len(jobs)} agents for {args.timesteps:,} steps each...")
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(_worker, algo, seed, args.timesteps, not args.raw_obs, args.out)
            for algo, seed in jobs
        ]
        for done, future in enumerate(as_completed(futures), 1):
            run = json.loads(future.result().read_text())
            runs.append(run)
            print(
                f"  [{done}/{len(jobs)}] {run['strategy']} seed {run['seed']}: "
                f"total return {run['metrics']['Total Return']:+.1%} "
                f"({run['train_seconds']:.0f}s)", flush=True,
            )

    table = summarise(runs)
    state = "raw" if args.raw_obs else "norm"
    table.to_csv(args.out / f"summary-{state}-{args.timesteps}.csv")
    shown = table[["Total Return", "CAGR", "Sharpe", "Max Drawdown", "Calmar"]]
    print("\nTest period 2022-2025\n" + shown.round(3).to_string(na_rep=""))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
