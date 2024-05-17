from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/buffers/replay.py`."""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from prl.buffers.sum_tree import SumTree
from prl.utils.types import Batch


class ReplayBuffer:
    def __init__(self, obs_shape: tuple[int, ...], action_shape: tuple[int, ...] | tuple[()], capacity: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
        self.obs[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_obs[self.pos] = next_obs
        self.dones[self.pos] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Batch:
        idx = np.random.randint(0, self.size, size=batch_size)
        return Batch(self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx])

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, obs=self.obs, actions=self.actions, rewards=self.rewards, next_obs=self.next_obs, dones=self.dones, pos=self.pos, size=self.size)

    def load(self, path: str | Path) -> None:
        payload = np.load(path)
        self.obs[:] = payload["obs"]
        self.actions[:] = payload["actions"]
        self.rewards[:] = payload["rewards"]
        self.next_obs[:] = payload["next_obs"]
        self.dones[:] = payload["dones"]
        self.pos = int(payload["pos"])
        self.size = int(payload["size"])

    def __len__(self) -> int:
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, obs_shape: tuple[int, ...], action_shape: tuple[int, ...] | tuple[()], capacity: int, alpha: float = 0.6, beta: float = 0.4, eps: float = 1e-6):
        super().__init__(obs_shape, action_shape, capacity)
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.max_priority = 1.0
        self.tree = SumTree(capacity)

    def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
        idx = self.pos
        super().add(obs, action, reward, next_obs, done)
        self.tree.update(idx, self.max_priority**self.alpha)

    def sample(self, batch_size: int) -> Batch:
        indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float32)
        segment = self.tree.total / batch_size
        for i in range(batch_size):
            mass = np.random.uniform(segment * i, segment * (i + 1))
            idx = self.tree.find_prefixsum_idx(mass)
            indices[i] = idx
            priorities[i] = self.tree.tree[idx + self.capacity - 1]
        probs = priorities / max(self.tree.total, self.eps)
        weights = (self.size * probs) ** (-self.beta)
        weights /= weights.max() + self.eps
        return Batch(self.obs[indices], self.actions[indices], self.rewards[indices], self.next_obs[indices], self.dones[indices], weights, indices)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        for idx, priority in zip(indices, priorities, strict=False):
            priority = float(abs(priority) + self.eps)
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(int(idx), priority**self.alpha)


class NStepReplayBuffer:
    def __init__(self, base: ReplayBuffer, n_step: int, gamma: float):
        self.base = base
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.queue: deque[tuple[Any, Any, float, Any, bool]] = deque(maxlen=n_step)

    def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
        self.queue.append((obs, action, reward, next_obs, done))
        if len(self.queue) < self.n_step and not done:
            return
        ret = 0.0
        final_next = next_obs
        final_done = done
        for i, (_, _, r, nobs, d) in enumerate(self.queue):
            ret += (self.gamma**i) * r
            final_next = nobs
            final_done = d
            if d:
                break
        first_obs, first_action, *_ = self.queue[0]
        self.base.add(first_obs, first_action, ret, final_next, final_done)
        if done:
            self.queue.clear()

    def sample(self, batch_size: int) -> Batch:
        return self.base.sample(batch_size)

    def __len__(self) -> int:
        return len(self.base)
