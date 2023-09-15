"""Simple English notes for `industrial_scheduling_rl/envs/domain_env.py`."""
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


class IndustrialSchedulingEnv:
    def __init__(self, max_steps=60, seed=None):
        self.observation_space = Box(0.0, 10.0, (9,))
        self.action_space = Discrete(6)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.machine_load = self.rng.integers(1, 5, size=3).astype(np.float32)
        self.queue = self.rng.integers(1, 6, size=3).astype(np.float32)
        self.due = self.rng.integers(3, 10, size=3).astype(np.float32)
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.machine_load, self.queue, self.due]).astype(np.float32)

    def step(self, action):
        job = int(action) % 3
        machine = int(action) // 3
        processing = 1.0 + 0.5 * job
        valid = self.queue[job] > 0
        if valid:
            self.queue[job] -= 1
            self.machine_load[machine] += processing
        self.machine_load = np.maximum(0.0, self.machine_load - 1.0)
        self.due -= 1.0
        tardy = float(np.maximum(0.0, -self.due).sum())
        utilization = float((self.machine_load > 0).mean())
        reward = utilization - 0.1 * self.queue.sum() - 0.2 * tardy - (1.0 if not valid else 0.0)
        if self.rng.random() < 0.25:
            j = self.rng.integers(0, 3)
            self.queue[j] += 1
            self.due[j] = self.rng.integers(3, 10)
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {"utilization": utilization, "tardy": tardy, "valid": valid}
