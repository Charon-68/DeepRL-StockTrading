import gymnasium as gym
import numpy as np

# Position of each FinRL indicator in configs.config.TECHNICAL_INDICATORS, by how it is scaled.
PRICE_LEVELS = ("boll_ub", "boll_lb", "close_30_sma", "close_60_sma")
OSCILLATOR_SCALE = {"rsi_30": 100.0, "cci_30": 200.0, "dx_30": 100.0}

# Relative price moves are a few percent. This brings them to the same size as the other inputs.
RELATIVE_GAIN = 10.0
CLIP = 10.0


class NormalizeObservationWrapper(gym.ObservationWrapper):
    """
    Rewrites FinRL's raw state as ratios, keeping its length and order.

    FinRL's state mixes cash (1,000,000), prices (100 to 4,300) and oscillators (RSI and DX
    run from 0 to 100, CCI from about -600 to 550).
    Fed directly to a small network, cash drowns everything else and DDPG's tanh output
    saturates to one constant action.

        cash             -> share of the portfolio held in cash
        close price      -> change since the previous day
        shares held      -> share of the portfolio held in that stock
        MACD, bands, SMA -> distance from the current close, relative to the close
        RSI, CCI, DX     -> divided by a fixed constant

    Nothing is fitted to data, so no statistic can leak from the test period into training,
    and a stock looks the same to the agent whether it trades at 200 or 2,000.
    """

    def __init__(self, env: gym.Env, indicators: list[str]):
        super().__init__(env)
        self.stock_dim = env.unwrapped.stock_dim
        self.indicators = list(indicators)
        unknown = set(indicators) - {"macd", *PRICE_LEVELS, *OSCILLATOR_SCALE}
        if unknown:
            raise ValueError(f"No scaling rule for indicators: {sorted(unknown)}")
        self.observation_space = gym.spaces.Box(
            low=-CLIP, high=CLIP, shape=env.observation_space.shape, dtype=np.float32
        )
        self._previous_close: np.ndarray | None = None

    def reset(self, **kwargs):
        self._previous_close = None
        return super().reset(**kwargs)

    def observation(self, observation) -> np.ndarray:
        state = np.asarray(observation, dtype=np.float64)
        n = self.stock_dim
        cash, close, shares = state[0], state[1 : 1 + n], state[1 + n : 1 + 2 * n]
        features = state[1 + 2 * n :].reshape(len(self.indicators), n)

        value = cash + close @ shares
        previous = close if self._previous_close is None else self._previous_close
        self._previous_close = close.copy()

        parts = [[cash / value], RELATIVE_GAIN * (close / previous - 1), close * shares / value]
        for name, feature in zip(self.indicators, features, strict=True):
            if name in OSCILLATOR_SCALE:
                parts.append(feature / OSCILLATOR_SCALE[name])
            elif name in PRICE_LEVELS:
                parts.append(RELATIVE_GAIN * (feature / close - 1))
            else:  # MACD is already a difference between two prices
                parts.append(RELATIVE_GAIN * feature / close)

        return np.clip(np.concatenate(parts), -CLIP, CLIP).astype(np.float32)
