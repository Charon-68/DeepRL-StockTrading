<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero-light.svg" alt="DeepRL-StockTrading: can DQN or DDPG beat buy-and-hold on ten Indian large caps? Portfolio value from 2022 to 2025, one line for each trained agent and a thick line for buy and hold.">
</picture>

**Two deep reinforcement learning agents learn to trade ten Indian stocks. This project checks whether they learned anything, by comparing them with buy-and-hold and with networks that were never trained.**

**The short answer: not clearly.** Over 2022–2025, five trained DDPG agents returned +61% on average, about the same as buying and holding (+59%) but with deeper losses along the way. Five DQN agents returned +47%. Single agents ended anywhere between +13% and +106%.

## What happened

Every agent starts with ₹1,000,000, trains on 2014–2021 and is played once on 2022–2025. Each filled dot is one trained agent, and each hollow dot is a network that was never trained. Within a row, every dot has a different random seed. The vertical bars are averages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/returns-by-seed-dark.svg">
  <img src="docs/assets/returns-by-seed-light.svg" alt="Total return of every run over 2022 to 2025. Untrained DQN: 20 runs from -7% to +119%, average +55%. Trained DQN: 5 runs from +13% to +79%, average +47%. Untrained DDPG: 20 runs from +1% to +126%, average +40%. Trained DDPG: 5 runs from +18% to +106%, average +61%. Buy and hold: +59%. Moving average: -17%.">
</picture>

| | Runs | Return | Sharpe ratio | Largest drop | Beat holding |
|---|---:|---:|---:|---:|---:|
| **DDPG, trained** | 5 | **+61.4%** | 0.74 | 23.2% | 3 of 5 |
| DDPG, untrained | 20 | +39.9% | 0.58 | 19.9% | 3 of 20 |
| **DQN, trained** | 5 | **+46.6%** | 0.68 | 21.5% | 1 of 5 |
| DQN, untrained | 20 | +55.4% | 0.62 | 22.8% | 9 of 20 |
| Buy and hold | 1 | +58.7% | **0.94** | **16.1%** | |
| Moving average | 1 | -17.2% | -0.16 | 32.9% | |

- **Training made no clear difference.** DDPG went from +40% to +61%, but if training did nothing, a gap this large would still appear about one time in four (permutation test, p = 0.25). DQN ended slightly below its untrained networks (p = 0.68). Five seeds would often miss even a gain of 30 points.
- **Buy-and-hold was the smoother ride.** Its Sharpe ratio, the return per unit of risk, is higher than the average of either agent. Only 3 of the 10 trained agents did better.
- **Untrained is a harder opponent than it sounds.** 17 of the 20 untrained DQN networks bought one to three stocks and practically never sold. In a rising market, that is buy-and-hold with random stocks.
- **DDPG trades too much.** It traded on 56% of days and paid 10.6% of its starting money in costs, on average.

The table shows the average over all runs. The Sharpe ratio assumes 252 trading days a year and no interest on cash. Buy-and-hold puts the same amount into each stock. The moving average strategy buys stocks above their 20-day average and sells those below it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/equity-dark.svg">
  <img src="docs/assets/equity-light.svg" alt="Portfolio value over the test period. Two panels, DQN and DDPG, with one thin line per seed and buy and hold as a thick line.">
</picture>

Every run is listed in [docs/results/runs.csv](docs/results/runs.csv).

## Try it

You need Python 3.11. The price data is already in the repository.

```bash
git clone https://github.com/Charon-68/DeepRL-StockTrading.git
cd DeepRL-StockTrading
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-finrl.txt

python -m scripts.benchmark --seeds 0 --timesteps 2000 --out results/quick
```

The last command trains both agents for a few seconds, to show that everything works. Do not trust its returns: with almost no training, this seed happens to end at +112% and +91%. That is why the results above use many seeds. For real runs:

| Command | What it does |
|---|---|
| `python -m scripts.benchmark` | Trains 5 seeds of each agent for 100,000 steps and prints the comparison |
| `python -m scripts.benchmark --timesteps 0 --seeds {0..19}` | Plays 20 untrained networks of each kind, as a control |
| `python -m scripts.plot_benchmark results/benchmark` | Draws the figures on this page from those two |
| `python -m scripts.train_dqn` | Trains one DQN for 500,000 steps and saves it |
| `python -m scripts.train_ddpg` | The same for DDPG |
| `python -m scripts.evaluate` | Tests the saved agents, and draws equity and drawdown curves |
| `python -m scripts.download_data` | Replaces the prices with fresh ones from Yahoo Finance. Yahoo rescales old prices after dividends, so results shift slightly |
| `python -m scripts.build_features` | Computes the indicators from those prices |

On an M1 MacBook Air, 100,000 steps took DQN 4 to 13 minutes and DDPG 18 to 29 minutes per seed, with other work running at the same time.

## How it works

```mermaid
flowchart TD
    A["Daily prices<br/>10 stocks, 2014 to 2025"] --> B["8 technical indicators<br/>build_features.py"]
    B --> C["FinRL trading environment<br/>0.1% cost per trade"]
    C --> D["State as ratios<br/>normalize_wrapper.py"]
    D --> E["DQN<br/>one of 21 actions"]
    D --> F["DDPG<br/>10 numbers from -1 to 1"]
    E --> G["Buy or sell up to<br/>100 shares per stock"]
    F --> G
    G --> C
    C -. "profit minus risk and costs<br/>reward_function.py" .-> E
    C -. "same reward" .-> F
```

Each day the agent sees 101 numbers: its cash, and for each stock the price change, the amount held and 8 indicators (MACD, two Bollinger bands, RSI, CCI, DX and two moving averages).

| | DQN | DDPG |
|---|---|---|
| Choice per day | Buy one stock, sell one stock, or hold | Buy or sell up to 100 shares of each stock |
| Learns | The value of each of 21 actions | A policy, and a critic that scores it |
| Explores by | Sometimes acting at random | Adding noise to its actions |

The reward is the day's profit in rupees, minus small penalties for risk and for trading:

```math
R_t = \Delta V_t - 0.01 \cdot \sigma_t V_{t-1} - 0.01 \cdot c_t
```

Here $V$ is the portfolio value, $\sigma$ the standard deviation of the last 20 daily returns, and $c$ the day's transaction costs. The result is multiplied by 0.0001, a comfortable size for the networks.

## Design decisions

- **Ratios instead of raw values.** FinRL's state mixes ₹1,000,000 of cash with indicators such as RSI, which runs from 0 to 100. Fed that directly, DDPG repeated the same one or two actions on every test day after 3,000 training steps. With ratios it acts differently almost every day, although 43% to 76% of its outputs still sit at their limit (three seeds each). Cash and holdings are now shares of the portfolio, prices and price-based indicators are relative, and the others are divided by a constant. Nothing is fitted to the data, so the test period cannot leak into training.
- **Untrained networks as a control.** In a rising market, most things that buy stocks make money. A trained agent has to beat a random one before its return means anything.
- **Several seeds, all shown.** Results of deep reinforcement learning vary a lot between seeds ([Agarwal et al., 2021](https://arxiv.org/abs/2108.13264)). Picking the best run would tell a very different story.
- **Buy-and-hold pays costs too.** It runs in the same environment, with the same fees and the same limit of 100 shares a day.

## Limits

- Ten of today's large companies were picked with hindsight, which flatters every strategy here, including buy-and-hold.
- The agents trade at the same closing price they have just seen. Real orders would get a slightly different price.
- There is one test period, and it is mostly a rising market.
- 100,000 steps is short: about 50 passes over the training years. Longer training was not tested.
- This is a learning project, not investment advice.

## Project layout

```text
configs/config.py      stocks, dates, costs and every hyperparameter
data/                  prices and indicators, 2014 to 2025
scripts/               the commands above
src/envs/              FinRL environment, 21-action wrapper, ratio state
src/reward/            the reward formula
src/agents/            DQN and DDPG, plus earlier PPO and SAC agents
src/strategies/        buy-and-hold and moving average
src/evaluation/        backtest and metrics
tests/                 run with pytest
```

## Built on

[FinRL](https://github.com/AI4Finance-Foundation/FinRL) for the trading environment and indicators ([paper](https://arxiv.org/abs/2011.09607)), and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) for [DQN](https://www.nature.com/articles/nature14236) and [DDPG](https://arxiv.org/abs/1509.02971).

[MIT licence](LICENSE).
