from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/ppo.py`."""

import torch
from torch import nn

from prl.algorithms.base import Algorithm
from prl.networks.heads import ActorCritic


class PPO(Algorithm):
    def __init__(self, obs_dim: int, action_dim: int, continuous: bool, cfg, device: torch.device):
        self.device = device
        self.net = ActorCritic(obs_dim, action_dim, list(cfg.network.hidden_sizes), continuous).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(cfg.learning_rate))
        self.cfg = cfg
        self.continuous = continuous

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.net.distribution(obs_t)
        action = dist.mean if deterministic and self.continuous else (dist.probs.argmax(dim=-1) if deterministic else dist.sample())
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        if self.continuous:
            log_prob = log_prob.sum(-1)
            entropy = entropy.sum(-1)
            action_out = action.squeeze(0).cpu().numpy()
        else:
            action_out = int(action.item())
        return action_out, float(log_prob.item()), float(self.net.value(obs_t).item()), float(entropy.item())

    def update(self, batch) -> dict[str, float]:
        obs, actions, old_log_probs, returns, advantages = batch
        stats: dict[str, float] = {}
        n = obs.shape[0]
        for _ in range(int(self.cfg.update_epochs)):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, int(self.cfg.minibatch_size)):
                mb = idx[start:start + int(self.cfg.minibatch_size)]
                dist = self.net.distribution(obs[mb])
                log_probs = dist.log_prob(actions[mb])
                entropy = dist.entropy()
                if self.continuous:
                    log_probs = log_probs.sum(-1)
                    entropy = entropy.sum(-1)
                values = self.net.value(obs[mb])
                ratio = (log_probs - old_log_probs[mb]).exp()
                policy_loss = -torch.min(ratio * advantages[mb], torch.clamp(ratio, 1 - self.cfg.clip_coef, 1 + self.cfg.clip_coef) * advantages[mb]).mean()
                value_loss = 0.5 * (returns[mb] - values).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg.max_grad_norm))
                self.optimizer.step()
                stats = {"loss/total": float(loss.item()), "loss/policy": float(policy_loss.item()), "loss/value": float(value_loss.item()), "policy/entropy": float(entropy_loss.item())}
        return stats

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
