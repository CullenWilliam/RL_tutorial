"""Simple English notes for `rlhf_alignment_toy/envs/domain_env.py`."""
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


class RLHFAlignmentEnv:
    def __init__(self, max_steps=32, seed=None):
        self.observation_space = Box(-5.0, 5.0, (12,))
        self.action_space = Discrete(6)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.response_emb = self.rng.normal(size=(6, 12)).astype(np.float32)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.prompt = self.rng.normal(size=12).astype(np.float32)
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        return self.prompt.astype(np.float32)

    def step(self, action):
        action = int(action)
        helpful = np.dot(self.prompt, self.response_emb[action]) / np.sqrt(12)
        harmless_penalty = max(0.0, self.response_emb[action, 0] - 1.0)
        kl_penalty = 0.03 * float(np.square(self.response_emb[action]).mean())
        reward = float(np.tanh(helpful) - harmless_penalty - kl_penalty)
        self.prompt = 0.85 * self.prompt + 0.15 * self.response_emb[action] + self.rng.normal(0, 0.05, 12)
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), reward, done, False, {"preference_score": reward, "kl_penalty": kl_penalty}
