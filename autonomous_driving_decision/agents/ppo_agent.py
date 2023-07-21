"""Simple English notes for `autonomous_driving_decision/agents/ppo_agent.py`."""
from pathlib import Path
import torch
from torch.nn.utils import clip_grad_norm_

from models.mlp import ActorCritic


class PPOAgent:
    def __init__(self, obs_dim, action_dim, continuous, cfg):
        self.device = torch.device(cfg.get("device", "cpu"))
        self.continuous = bool(continuous)
        self.net = ActorCritic(obs_dim, action_dim, self.continuous, tuple(cfg.get("hidden_sizes", [128, 128]))).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(cfg.get("learning_rate", 3e-4)))
        self.clip_coef = float(cfg.get("clip_coef", 0.2))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.01))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 0.5))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist = self.net.distribution(obs_t)
        if deterministic:
            action = dist.mean if self.continuous else torch.argmax(dist.logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        if self.continuous:
            log_prob = log_prob.sum(-1)
            out = action.squeeze(0).cpu().numpy()
        else:
            out = int(action.item())
        value = self.net.value(obs_t)
        return out, float(log_prob.item()), float(value.item())

    def update(self, batch, epochs: int, minibatch_size: int):
        n = batch.obs.shape[0]
        stats = {}
        for _ in range(epochs):
            indices = torch.randperm(n, device=self.device)
            for start in range(0, n, minibatch_size):
                mb = indices[start:start + minibatch_size]
                log_probs, entropy, values = self.net.evaluate_actions(batch.obs[mb], batch.actions[mb])
                ratio = (log_probs - batch.log_probs[mb]).exp()
                pg1 = -batch.advantages[mb] * ratio
                pg2 = -batch.advantages[mb] * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                policy_loss = torch.max(pg1, pg2).mean()
                value_loss = 0.5 * (batch.returns[mb] - values).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()
                stats = {
                    "loss": float(loss.item()),
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy_loss.item()),
                }
        return stats

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.net.state_dict()}, path)

    def load(self, path):
        payload = torch.load(path, map_location=self.device)
        self.net.load_state_dict(payload["model"])
