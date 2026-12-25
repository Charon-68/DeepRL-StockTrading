"""Compare the trained agents with the baselines on the 2022-2025 test period."""

import argparse

import pandas as pd
from stable_baselines3 import DDPG, DQN

from configs.config import BASE_DIR, MODELS_DIR_DDPG, MODELS_DIR_DQN, PROCESSED_DATA_PATH
from src.envs.stock_env import create_test_env, create_test_env_discrete
from src.evaluation.backtest import run_backtest
from src.evaluation.metrics import compute_metrics
from src.strategies.buy_and_hold import run_buy_and_hold
from src.strategies.moving_average import run_ma_strategy
from src.visualization.plots import save_drawdown_curve, save_equity_curve, save_metric_bar

RESULTS_DIR = BASE_DIR / "results"

MODELS = {
    "DQN": MODELS_DIR_DQN / "dqn_run_1_final.zip",
    "DDPG": MODELS_DIR_DDPG / "ddpg_run_1_final.zip",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-obs", action="store_true",
        help="for models trained on FinRL's raw state, before observations were normalised",
    )
    normalize_obs = not parser.parse_args(argv).raw_obs

    df = pd.read_csv(PROCESSED_DATA_PATH)
    portfolios = {}

    for name, algorithm, make_env in [
        ("DQN", DQN, create_test_env_discrete),
        ("DDPG", DDPG, create_test_env),
    ]:
        if not MODELS[name].exists():
            print(f"Skipping {name}: no model at {MODELS[name]}")
            print(f"  Train it with: python -m scripts.train_{name.lower()}")
            continue
        env = make_env(df, normalize_obs=normalize_obs)
        portfolios[name] = run_backtest(algorithm.load(MODELS[name]), env)

    env = create_test_env(df)
    portfolios["Buy & Hold"] = run_buy_and_hold(env)
    portfolios["Moving Average"] = run_ma_strategy(create_test_env(df), df)
    dates = pd.to_datetime(env.unwrapped.date_memory)

    results = {name: compute_metrics(values) for name, values in portfolios.items()}
    table = pd.DataFrame(results).T
    print(f"\nTest period {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}\n")
    print(table.round(3).to_string())

    figures = RESULTS_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "evaluation_metrics.csv")
    save_equity_curve(portfolios, dates, figures / "equity_curve.png")
    save_drawdown_curve(portfolios, dates, figures / "drawdown.png")
    save_metric_bar(results, "Sharpe", figures / "sharpe_bar.png")
    save_metric_bar(results, "Total Return", figures / "return_bar.png")
    print(f"\nSaved metrics and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
