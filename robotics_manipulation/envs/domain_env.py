"""Simple English notes for `robotics_manipulation/envs/domain_env.py`."""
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


class RoboticsManipulationEnv:
    metadata = {"render_modes": []}

    def __init__(self, max_steps=80, seed=None):
        self.observation_space = Box(-5.0, 5.0, (8,))
        self.action_space = Box(-1.0, 1.0, (3,))
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ee = self.rng.uniform(-1.0, 1.0, size=3)
        self.vel = np.zeros(3)
        self.target = self.rng.uniform(-1.5, 1.5, size=3)
        self.gripper = np.array([0.0])
        self.step_count = 0
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.ee, self.vel, self.target - self.ee, self.gripper])[:8].astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.vel = 0.65 * self.vel + 0.12 * action
        self.ee = self.ee + self.vel
        self.step_count += 1
        dist = float(np.linalg.norm(self.target - self.ee))
        success = dist < 0.08
        reward = -dist - 0.02 * float(np.square(action).sum()) + (10.0 if success else 0.0)
        done = success or self.step_count >= self.max_steps
        return self._obs(), reward, done, False, {"success": success, "distance": dist}
