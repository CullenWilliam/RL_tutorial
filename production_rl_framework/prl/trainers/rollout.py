from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/trainers/rollout.py`."""

import numpy as np
import torch


class PPORolloutBuffer:
    def __init__(self, device: torch.device):
        self.device = device
        self.data: list[tuple] = []

    def add(self, obs, action, log_prob: float, reward: float, done: bool, value: float) -> None:
        self.data.append((np.asarray(obs, dtype=np.float32), np.asarray(action), log_prob, reward, done, value))

    def compute(self, last_value: float, gamma: float, gae_lambda: float):
        obs, actions, logp, rewards, dones, values = zip(*self.data, strict=True)
        vals = list(values) + [last_value]
        adv = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[t])
            delta = rewards[t] + gamma * vals[t + 1] * mask - vals[t]
            gae = delta + gamma * gae_lambda * mask * gae
            adv[t] = gae
        returns = adv + np.asarray(values, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        actions_arr = np.asarray(actions)
        action_dtype = torch.float32 if actions_arr.dtype.kind == "f" else torch.long
        return (
            torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device),
            torch.as_tensor(actions_arr, dtype=action_dtype, device=self.device),
            torch.as_tensor(logp, dtype=torch.float32, device=self.device),
            torch.as_tensor(returns, dtype=torch.float32, device=self.device),
            torch.as_tensor(adv, dtype=torch.float32, device=self.device),
        )

    def clear(self) -> None:
        self.data.clear()
