"""Simple English notes for `autonomous_driving_decision/envs/domain_env.py`."""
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


class DrivingDecisionEnv:
    def __init__(self, max_steps=120, seed=None):
        self.observation_space = Box(-10.0, 10.0, (6,))
        self.action_space = Discrete(5)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.lane = 1.0
        self.speed = 0.45
        self.front_gap = self.rng.uniform(0.4, 1.0)
        self.target_speed = 0.7
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        return np.array([self.lane, self.speed, self.front_gap, self.target_speed, np.sin(self.step_count / 10), np.cos(self.step_count / 10)], dtype=np.float32)

    def step(self, action):
        accel = [0.0, 0.06, -0.08, 0.0, 0.0][int(action)]
        lane_shift = [-1.0, 0.0, 0.0, -1.0, 1.0][int(action)]
        old_speed = self.speed
        self.speed = float(np.clip(self.speed + accel, 0.0, 1.2))
        self.lane = float(np.clip(self.lane + lane_shift, 0.0, 2.0))
        self.front_gap += self.rng.normal(0.0, 0.04) - 0.04 * self.speed
        self.step_count += 1
        collision = self.front_gap < 0.05
        comfort = -abs(self.speed - old_speed) - 0.05 * abs(lane_shift)
        reward = self.speed - abs(self.speed - self.target_speed) + comfort - (20.0 if collision else 0.0)
        done = collision or self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {"collision": collision, "comfort": comfort}
