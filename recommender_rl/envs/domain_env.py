"""Simple English notes for `recommender_rl/envs/domain_env.py`."""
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


class RecommenderEnv:
    def __init__(self, max_steps=40, seed=None):
        self.observation_space = Box(-5.0, 5.0, (10,))
        self.action_space = Discrete(8)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.item_emb = self.rng.normal(size=(8, 10)).astype(np.float32)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.user = self.rng.normal(size=10).astype(np.float32)
        self.fatigue = np.zeros(8, dtype=np.float32)
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        return self.user.astype(np.float32)

    def step(self, action):
        action = int(action)
        affinity = float(np.dot(self.user, self.item_emb[action]) / np.sqrt(10))
        click_prob = 1.0 / (1.0 + np.exp(-(affinity - self.fatigue[action])))
        click = self.rng.random() < click_prob
        watch = click_prob * (1.0 - 0.2 * self.fatigue[action])
        reward = (1.0 if click else -0.05) + 0.4 * watch
        self.user = 0.9 * self.user + 0.1 * self.item_emb[action] + self.rng.normal(0, 0.03, 10)
        self.fatigue *= 0.95
        self.fatigue[action] += 0.2
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {"click": click, "watch": watch}
