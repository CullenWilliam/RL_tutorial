"""Simple English notes for `industrial_scheduling_rl/agents/dqn_agent.py`."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from models.mlp import QNetwork


class DQNAgent:
    def __init__(self, obs_dim, action_dim, cfg):
        self.device = torch.device(cfg.get("device", "cpu"))
        self.action_dim = int(action_dim)
        self.q = QNetwork(obs_dim, action_dim, tuple(cfg.get("hidden_sizes", [128, 128]))).to(self.device)
        self.target = QNetwork(obs_dim, action_dim, tuple(cfg.get("hidden_sizes", [128, 128]))).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=float(cfg.get("learning_rate", 1e-3)))
        self.gamma = float(cfg.get("gamma", 0.99))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 10.0))
        self.update_steps = 0

    @torch.no_grad()
    def act(self, obs, epsilon=0.05):
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_dim))
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(torch.argmax(self.q(obs_t), dim=-1).item())

    def update(self, replay, batch_size: int, target_update_interval: int):
        batch = replay.sample(batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)
        q_sa = self.q(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_obs).max(dim=1).values
            target = rewards + self.gamma * (1.0 - dones) * next_q
        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grad_norm_(self.q.parameters(), self.max_grad_norm)
        self.opt.step()
        self.update_steps += 1
        if self.update_steps % target_update_interval == 0:
            self.target.load_state_dict(self.q.state_dict())
        return {"loss": float(loss.item()), "q_mean": float(q_sa.mean().item())}

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.q.state_dict(), "target": self.target.state_dict()}, path)

    def load(self, path):
        payload = torch.load(path, map_location=self.device)
        self.q.load_state_dict(payload["model"])
        self.target.load_state_dict(payload.get("target", payload["model"]))
