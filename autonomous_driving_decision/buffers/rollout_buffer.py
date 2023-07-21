"""Simple English notes for `autonomous_driving_decision/buffers/rollout_buffer.py`."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.actions, self.log_probs = [], [], []
        self.rewards, self.dones, self.values = [], [], []

    def add(self, obs, action, log_prob, reward, done, value):
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(float(value))

    def compute(self, last_value: float, gamma: float, gae_lambda: float, device: str):
        values = self.values + [float(last_value)]
        advantages = np.zeros(len(self.rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(self.rewards))):
            mask = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * values[t + 1] * mask - values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - advantages.mean()) / adv_std
        actions = np.asarray(self.actions)
        if actions.dtype.kind in "iu":
            action_tensor = torch.as_tensor(actions, dtype=torch.long, device=device)
        else:
            action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
        return RolloutBatch(
            obs=torch.as_tensor(np.asarray(self.obs), dtype=torch.float32, device=device),
            actions=action_tensor,
            log_probs=torch.as_tensor(self.log_probs, dtype=torch.float32, device=device),
            returns=torch.as_tensor(returns, dtype=torch.float32, device=device),
            advantages=torch.as_tensor(advantages, dtype=torch.float32, device=device),
            values=torch.as_tensor(self.values, dtype=torch.float32, device=device),
        )
