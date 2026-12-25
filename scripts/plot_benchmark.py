"""
Draw the README figures from finished benchmark runs, in a light and a dark version.

    python -m scripts.plot_benchmark results/benchmark

Every line and dot is one run from the JSON files that scripts/benchmark.py wrote.
The same runs are saved as docs/results/runs.csv, one row each.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.config import BASE_DIR

ASSETS = BASE_DIR / "docs" / "assets"
RUNS_TABLE = BASE_DIR / "docs" / "results" / "runs.csv"

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e4e4e4",
              "DQN": "#257de0", "DDPG": "#f47230"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2a2f37",
             "DQN": "#338ced", "DDPG": "#e76624"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "svg.hashsalt": "deeprl",  # stable ids, so unchanged figures give unchanged files
})


def load_runs(folder: Path) -> list[dict]:
    """Every run below a folder. Copies and repeated baselines count once."""
    runs = {}
    for path in sorted(folder.rglob("*.json")):
        data = json.loads(path.read_text())
        for run in data if isinstance(data, list) else [data]:
            key = run["strategy"], run.get("seed"), run.get("timesteps")
            if runs.setdefault(key, run)["portfolio"] != run["portfolio"]:
                raise SystemExit(f"{path} has another result for {key[0]} seed {key[1]}.")

    for name in sorted({strategy for strategy, _, _ in runs}):
        steps = sorted({s for strategy, _, s in runs if strategy == name and s is not None})
        if len(steps) > 1:
            lengths = " and ".join(f"{s:,}" for s in steps)
            raise SystemExit(f"{name} has runs of {lengths} steps. Draw one length at a time.")
    return list(runs.values())


def runs_table(runs: list[dict]) -> pd.DataFrame:
    """One row per run: strategy, seed, training steps and every metric."""
    table = pd.DataFrame([
        {"strategy": r["strategy"], "seed": r.get("seed"), "timesteps": r.get("timesteps"),
         **r["metrics"]}
        for r in runs
    ]).astype({"seed": "Int64", "timesteps": "Int64"})
    return table.sort_values(["strategy", "seed"], ignore_index=True)


def _save(figure, name: str, theme: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / f"{name}-{theme}.svg"
    figure.savefig(path, facecolor=figure.get_facecolor(), metadata={"Date": None})
    plt.close(figure)
    print(f"  {path.relative_to(BASE_DIR)} ({path.stat().st_size // 1024} KB)")


def plot_returns(runs: list[dict], theme: str) -> None:
    """One dot per seed: does training beat an untrained network, and either beat holding?"""
    c = THEMES[theme]
    rows = [r for r in (
        "DQN (untrained)", "DQN", "DQN (raw state)",
        "DDPG (untrained)", "DDPG", "DDPG (raw state)",
    ) if any(run["strategy"] == r for run in runs)]

    figure, axes = plt.subplots(figsize=(10, 0.62 * len(rows) + 1.5), facecolor=c["surface"])
    axes.set_facecolor(c["surface"])
    for y, name in enumerate(rows):
        values = [100 * r["metrics"]["Total Return"] for r in runs if r["strategy"] == name]
        color = c[name.split()[0]]
        hollow = "untrained" in name
        axes.scatter(
            values, np.full(len(values), y), s=70 if hollow else 110, zorder=3, linewidths=1.6,
            facecolors="none" if hollow else color, edgecolors=color if hollow else c["surface"],
        )
        axes.plot([np.mean(values)] * 2, [y - 0.32, y + 0.32], color=c["ink"], lw=2.4, zorder=4)

    for name, side in (("Buy & Hold", "left"), ("Moving Average", "right")):
        value = next(100 * r["metrics"]["Total Return"] for r in runs if r["strategy"] == name)
        axes.axvline(value, color=c["muted"], lw=1.4, ls=(0, (4, 3)), zorder=1)
        axes.text(value + (1.5 if side == "left" else -1.5), -0.72, f"{name} {value:+.0f}%",
                  color=c["muted"], fontsize=11, ha=side, va="center")

    axes.set_yticks(range(len(rows)), rows, fontsize=12, color=c["ink"])
    axes.set_ylim(len(rows) - 0.5, -1.1)
    axes.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    axes.set_xlabel("Total return over the 2022–2025 test period", color=c["muted"], fontsize=11)
    axes.tick_params(colors=c["muted"], length=0)
    axes.tick_params(axis="y", labelcolor=c["ink"])
    axes.grid(axis="x", color=c["grid"], lw=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    figure.tight_layout()
    _save(figure, "returns-by-seed", theme)


def plot_equity(runs: list[dict], theme: str) -> None:
    """Every trained seed as a thin line, with buy and hold on top."""
    c = THEMES[theme]
    figure, panels = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, facecolor=c["surface"])
    hold = next(r for r in runs if r["strategy"] == "Buy & Hold")
    dates = pd.to_datetime(hold["dates"])
    for axes, name in zip(panels, ("DQN", "DDPG"), strict=True):
        axes.set_facecolor(c["surface"])
        for run in (r for r in runs if r["strategy"] == name):
            axes.plot(dates, np.array(run["portfolio"]) / 1e6, color=c[name], lw=1.3, alpha=0.75)
        axes.plot(dates, np.array(hold["portfolio"]) / 1e6, color=c["ink"], lw=2)
        count = sum(r["strategy"] == name for r in runs)
        axes.set_title(f"{name}, {count} seeds", loc="left", color=c["ink"], fontsize=12.5)
        axes.grid(axis="y", color=c["grid"], lw=0.8)
        axes.tick_params(colors=c["muted"], length=0)
        axes.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        axes.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        axes.spines[:].set_visible(False)
    panels[0].set_ylabel("Portfolio value, million rupees", color=c["muted"])
    panels[1].plot([], [], color=c["ink"], lw=2, label="Buy & Hold")
    panels[1].legend(frameon=False, labelcolor=c["ink"], loc="upper left")
    figure.tight_layout()
    _save(figure, "equity", theme)


def plot_hero(runs: list[dict], theme: str) -> None:
    """README banner. The curves are the same runs as in the results figure."""
    c = THEMES[theme]
    figure = plt.figure(figsize=(12, 3.4), facecolor=c["surface"])
    axes = figure.add_axes([0.42, 0.06, 0.58, 0.88], facecolor="none")
    axes.axis("off")
    step = 4  # every fourth day is plenty at this size
    for name in ("DQN", "DDPG"):
        for run in (r for r in runs if r["strategy"] == name):
            axes.plot(run["portfolio"][::step], color=c[name], lw=1.6, alpha=0.6)
    hold = next(r for r in runs if r["strategy"] == "Buy & Hold")
    axes.plot(hold["portfolio"][::step], color=c["ink"], lw=2.6)
    axes.margins(x=0.01, y=0.04)

    figure.text(0.03, 0.62, "DeepRL-StockTrading", fontsize=30, weight="bold", color=c["ink"])
    figure.text(0.03, 0.44, "Can DQN or DDPG beat buy-and-hold", fontsize=16, color=c["muted"])
    figure.text(0.03, 0.32, "on ten Indian large caps?", fontsize=16, color=c["muted"])
    for x, name in ((0.03, "DQN"), (0.105, "DDPG"), (0.19, "Buy & Hold")):
        color = c.get(name, c["ink"])
        figure.add_artist(plt.Line2D([x, x + 0.018], [0.165, 0.165], color=color, lw=3))
        figure.text(x + 0.024, 0.165, name, fontsize=11.5, color=c["ink"], va="center")
    _save(figure, "hero", theme)


def main():
    parser = argparse.ArgumentParser(description="Draw the README figures.")
    parser.add_argument("runs", type=Path, help="folder with the benchmark JSON files")
    runs = load_runs(parser.parse_args().runs)
    RUNS_TABLE.parent.mkdir(parents=True, exist_ok=True)
    runs_table(runs).round(6).to_csv(RUNS_TABLE, index=False)
    print(f"{len(runs)} runs, listed in {RUNS_TABLE.relative_to(BASE_DIR)}")
    for theme in THEMES:
        plot_hero(runs, theme)
        plot_returns(runs, theme)
        plot_equity(runs, theme)


if __name__ == "__main__":
    main()
