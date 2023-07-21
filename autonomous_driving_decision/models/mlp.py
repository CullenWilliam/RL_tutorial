"""Simple English notes for `autonomous_driving_decision/models/mlp.py`."""
import torch
from torch import nn


def init_layer(layer: nn.Linear, std: float = 1.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_sizes=(128, 128), activation=nn.Tanh):
        super().__init__()
        layers = []
        last = input_dim
        for hidden in hidden_sizes:
            layers += [init_layer(nn.Linear(last, hidden)), activation()]
            last = hidden
        layers.append(init_layer(nn.Linear(last, output_dim), std=0.01))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, continuous: bool, hidden_sizes=(128, 128), log_std_init=-0.5):
        super().__init__()
        self.continuous = continuous
        self.actor = MLP(obs_dim, action_dim, hidden_sizes)
        self.critic = MLP(obs_dim, 1, hidden_sizes)
        if continuous:
            self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def distribution(self, obs):
        logits_or_mean = self.actor(obs)
        if self.continuous:
            std = self.log_std.exp().expand_as(logits_or_mean)
            return torch.distributions.Normal(logits_or_mean, std)
        return torch.distributions.Categorical(logits=logits_or_mean)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def act(self, obs):
        dist = self.distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        if self.continuous:
            log_prob = log_prob.sum(-1)
        return action, log_prob, self.value(obs)

    def evaluate_actions(self, obs, actions):
        dist = self.distribution(obs)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        if self.continuous:
            log_prob = log_prob.sum(-1)
            entropy = entropy.sum(-1)
        return log_prob, entropy, self.value(obs)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes=(128, 128)):
        super().__init__()
        self.q = MLP(obs_dim, action_dim, hidden_sizes, activation=nn.ReLU)

    def forward(self, obs):
        return self.q(obs)
