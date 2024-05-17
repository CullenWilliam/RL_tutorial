from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/networks/heads.py`."""

import torch
from torch import nn
from torch.distributions import Categorical, Normal

from prl.networks.encoders import MLP


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], continuous: bool):
        super().__init__()
        self.continuous = continuous
        self.actor = MLP(obs_dim, action_dim, hidden_sizes)
        self.critic = MLP(obs_dim, 1, hidden_sizes)
        if continuous:
            self.log_std = nn.Parameter(torch.zeros(action_dim))

    def distribution(self, obs: torch.Tensor):
        out = self.actor(obs)
        if self.continuous:
            return Normal(out, self.log_std.exp().expand_as(out))
        return Categorical(logits=out)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], dueling: bool = False):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.feature = MLP(obs_dim, hidden_sizes[-1], hidden_sizes[:-1])
            self.advantage = nn.Linear(hidden_sizes[-1], action_dim)
            self.value = nn.Linear(hidden_sizes[-1], 1)
        else:
            self.net = MLP(obs_dim, action_dim, hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.dueling:
            return self.net(obs)
        feat = torch.relu(self.feature(obs))
        adv = self.advantage(feat)
        val = self.value(feat)
        return val + adv - adv.mean(dim=1, keepdim=True)


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], max_action: float = 1.0):
        super().__init__()
        self.max_action = max_action
        self.net = MLP(obs_dim, action_dim, hidden_sizes)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.max_action * torch.tanh(self.net(obs))


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int], log_std_bounds: tuple[float, float] = (-20, 2)):
        super().__init__()
        self.net = MLP(obs_dim, 2 * action_dim, hidden_sizes)
        self.log_std_bounds = log_std_bounds

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, *self.log_std_bounds)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        dist = Normal(mean, log_std.exp())
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)


class ContinuousQ(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int]):
        super().__init__()
        self.net = MLP(obs_dim + action_dim, 1, hidden_sizes)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))
