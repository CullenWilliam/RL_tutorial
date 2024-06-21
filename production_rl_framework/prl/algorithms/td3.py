from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/td3.py`."""

import torch
import torch.nn.functional as F

from prl.algorithms.base import Algorithm
from prl.networks.heads import ContinuousQ, DeterministicActor
from prl.utils.types import Batch


class TD3(Algorithm):
    def __init__(self, obs_dim: int, action_dim: int, cfg, device: torch.device):
        self.device = device
        hidden = list(cfg.network.hidden_sizes)
        self.actor = DeterministicActor(obs_dim, action_dim, hidden).to(device)
        self.actor_target = DeterministicActor(obs_dim, action_dim, hidden).to(device)
        self.q1 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.q2 = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.q1_target = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.q2_target = ContinuousQ(obs_dim, action_dim, hidden).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(cfg.learning_rate))
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=float(cfg.learning_rate))
        self.cfg = cfg
        self.step = 0

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(obs_t)
        if not deterministic:
            action += torch.randn_like(action) * float(self.cfg.exploration_noise)
        return action.clamp(-1, 1).squeeze(0).cpu().numpy()

    def update(self, batch: Batch) -> dict[str, float]:
        self.step += 1
        obs = torch.as_tensor(batch.obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device).view(-1, 1)
        next_obs = torch.as_tensor(batch.next_obs, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device).view(-1, 1)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * float(self.cfg.target_policy_noise)).clamp(-float(self.cfg.target_noise_clip), float(self.cfg.target_noise_clip))
            next_action = (self.actor_target(next_obs) + noise).clamp(-1, 1)
            target_q = torch.min(self.q1_target(next_obs, next_action), self.q2_target(next_obs, next_action))
            target = rewards + float(self.cfg.gamma) * (1 - dones) * target_q
        q_loss = F.mse_loss(self.q1(obs, actions), target) + F.mse_loss(self.q2(obs, actions), target)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_opt.step()
        actor_loss = torch.tensor(0.0, device=self.device)
        if self.step % int(self.cfg.policy_delay) == 0:
            actor_loss = -self.q1(obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            self._soft_update()
        return {"loss/q": float(q_loss.item()), "loss/actor": float(actor_loss.item())}

    def _soft_update(self) -> None:
        tau = float(self.cfg.tau)
        for net, target in [(self.actor, self.actor_target), (self.q1, self.q1_target), (self.q2, self.q2_target)]:
            for p, tp in zip(net.parameters(), target.parameters(), strict=True):
                tp.data.mul_(1 - tau).add_(tau * p.data)

    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
