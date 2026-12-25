import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

INK = "#191919"
MUTED = "#666666"

# One fixed colour per strategy, so it never changes between figures.
COLORS = {
    "DQN": "#257de0",
    "DDPG": "#f47230",
    "Moving Average": "#00b894",
    "Buy & Hold": INK,
}


def _axes(title: str, size=(10, 5)):
    figure, axes = plt.subplots(figsize=size)
    axes.set_title(title, loc="left", color=INK, fontsize=13)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.grid(axis="y", color="#e4e4e4", linewidth=0.8)
    axes.tick_params(colors=MUTED, length=0)
    axes.set_axisbelow(True)
    return figure, axes


def _save(figure, filename) -> None:
    figure.tight_layout()
    figure.savefig(filename, dpi=160)
    plt.close(figure)


def save_equity_curve(portfolios: dict, dates, filename) -> None:
    figure, axes = _axes("Portfolio value on the test period (₹ million)")
    for name, values in portfolios.items():
        axes.plot(dates, np.asarray(values) / 1e6, label=name, color=COLORS.get(name), linewidth=2)
    axes.legend(frameon=False)
    _save(figure, filename)


def save_drawdown_curve(portfolios: dict, dates, filename) -> None:
    figure, axes = _axes("Drawdown from the previous peak (%)")
    for name, values in portfolios.items():
        values = np.asarray(values)
        drawdown = 100 * (values / np.maximum.accumulate(values) - 1)
        axes.plot(dates, drawdown, label=name, color=COLORS.get(name), linewidth=2)
    axes.legend(frameon=False)
    _save(figure, filename)


def save_metric_bar(results: dict, metric: str, filename) -> None:
    figure, axes = _axes(metric, size=(7, 4))
    names = list(results)
    bars = axes.bar(
        names, [results[name][metric] for name in names],
        color=[COLORS.get(name, MUTED) for name in names], width=0.5,
    )
    axes.bar_label(bars, fmt="%.2f", color=INK, padding=3)
    axes.axhline(0, color=MUTED, linewidth=0.8)
    _save(figure, filename)
