from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/dqn.py`."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from prl.algorithms.base import Algorithm
from prl.networks.heads import QNetwork
from prl.utils.types import Batch


class DQN(Algorithm):
    def __init__(self, obs_dim: int, action_dim: int, cfg, device: torch.device):
        self.device = device
        self.action_dim = action_dim
        hidden = list(cfg.network.hidden_sizes)
        self.q = QNetwork(obs_dim, action_dim, hidden, dueling=bool(cfg.dueling)).to(device)
        self.target = QNetwork(obs_dim, action_dim, hidden, dueling=bool(cfg.dueling)).to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=float(cfg.learning_rate))
        self.gamma = float(cfg.gamma)
        self.double_dqn = bool(cfg.double_dqn)
        self.max_grad_norm = float(cfg.max_grad_norm)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False, epsilon: float = 0.0):
        if not deterministic and np.random.random() < epsilon:
            return int(np.random.randint(self.action_dim))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(obs_t).argmax(dim=1).item())

    def update(self, batch: Batch) -> dict[str, float]:
        obs = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.long, device=self.device).view(-1, 1)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device).view(-1, 1)
        next_obs = torch.as_tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device).view(-1, 1)
        weights = torch.as_tensor(batch.weights, dtype=torch.float32, device=self.device).view(-1, 1) if batch.weights is not None else torch.ones_like(rewards)
        q = self.q(obs).gather(1, actions)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target(next_obs).gather(1, next_actions)
            else:
                next_q = self.target(next_obs).max(dim=1, keepdim=True).values
            target = rewards + self.gamma * (1 - dones) * next_q
        td_error = target - q
        loss = (weights * F.smooth_l1_loss(q, target, reduction="none")).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {"loss/q": float(loss.item()), "q/mean": float(q.mean().item()), "td_error/mean": float(td_error.abs().mean().item())}

    def sync_target(self) -> None:
        self.target.load_state_dict(self.q.state_dict())

    def state_dict(self) -> dict:
        return {"q": self.q.state_dict(), "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.q.load_state_dict(state["q"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
