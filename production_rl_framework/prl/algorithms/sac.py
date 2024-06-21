from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/sac.py`."""

import torch
import torch.nn.functional as F
from torch import nn

from prl.algorithms.base import Algorithm
from prl.networks.heads import ContinuousQ, GaussianActor
from prl.utils.types import Batch


class SAC(Algorithm):
    def __init__(self, obs_dim: int, action_dim: int, cfg, device: torch.device):
        self.device = device
        hidden = list(cfg.network.hidden_sizes)
        self.actor = GaussianActor(obs_dim, action_dim, hidden).to(device)
        self.q1 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.q2 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.tq1 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.tq2 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())
        lr = float(cfg.learning_rate)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gamma = float(cfg.gamma)
        self.tau = float(cfg.tau)
        self.auto_alpha = bool(cfg.automatic_entropy_tuning)
        self.target_entropy = -float(action_dim) if cfg.target_entropy == "auto" else float(cfg.target_entropy)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.alpha = float(cfg.alpha)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mean, _ = self.actor(obs_t)
        action = torch.tanh(mean) if deterministic else self.actor.sample(obs_t)[0]
        return action.squeeze(0).cpu().numpy()

    def update(self, batch: Batch) -> dict[str, float]:
        obs = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device).view(-1, 1)
        next_obs = torch.as_tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device).view(-1, 1)
        alpha = self.log_alpha.exp() if self.auto_alpha else torch.tensor(self.alpha, device=self.device)
        with torch.no_grad():
            next_action, next_logp = self.actor.sample(next_obs)
            next_q = torch.min(self.tq1(next_obs, next_action), self.tq2(next_obs, next_action)) - alpha * next_logp
            target = rewards + self.gamma * (1 - dones) * next_q
        q1_loss = F.mse_loss(self.q1(obs, actions), target)
        q2_loss = F.mse_loss(self.q2(obs, actions), target)
        q_loss = q1_loss + q2_loss
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_opt.step()
        new_action, logp = self.actor.sample(obs)
        actor_loss = (alpha * logp - torch.min(self.q1(obs, new_action), self.q2(obs, new_action))).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        alpha_loss = torch.tensor(0.0, device=self.device)
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
        self._soft_update()
        return {"loss/q": float(q_loss.item()), "loss/actor": float(actor_loss.item()), "loss/alpha": float(alpha_loss.item()), "alpha": float(alpha.item())}

    def _soft_update(self) -> None:
        for net, target in [(self.q1, self.tq1), (self.q2, self.tq2)]:
            for p, tp in zip(net.parameters(), target.parameters(), strict=True):
                tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(), "tq1": self.tq1.state_dict(), "tq2": self.tq2.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.tq1.load_state_dict(state["tq1"])
        self.tq2.load_state_dict(state["tq2"])
