"""Simple English notes for `financial_trading_rl/envs/domain_env.py`."""
import numpy as np


class Discrete:
    def __init__(self, n: int):
        self.n = int(n)

    def sample(self):
        return int(np.random.randint(self.n))


class Box:
    def __init__(self, low, high, shape, dtype=np.float32):
        self.low = np.full(shape, low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype)
        self.shape = tuple(shape)
        self.dtype = dtype

    def sample(self):
        return np.random.uniform(self.low, self.high).astype(self.dtype)


class TradingEnv:
    def __init__(self, max_steps=200, seed=None, fee=0.001):
        self.observation_space = Box(-5.0, 5.0, (7,))
        self.action_space = Discrete(3)
        self.max_steps = max_steps
        self.fee = fee
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.returns = self.rng.normal(0.0005, 0.012, self.max_steps + 20)
        self.price = 1.0
        self.position = 0
        self.equity = 1.0
        self.step_count = 5
        return self._obs(), {}

    def _obs(self):
        window = self.returns[self.step_count-5:self.step_count]
        return np.array([*window, self.position, self.equity - 1.0], dtype=np.float32)

    def step(self, action):
        new_position = int(action) - 1
        trade_cost = self.fee * abs(new_position - self.position)
        ret = float(self.returns[self.step_count])
        pnl = self.position * ret - trade_cost
        self.equity *= (1.0 + pnl)
        self.position = new_position
        self.step_count += 1
        drawdown_penalty = max(0.0, 0.8 - self.equity)
        reward = pnl * 100.0 - drawdown_penalty
        done = self.step_count >= self.max_steps or self.equity <= 0.5
        return self._obs(), float(reward), done, False, {"equity": self.equity, "pnl": pnl}
