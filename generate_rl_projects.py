"""Simple English notes for `generate_rl_projects.py`."""
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent


PROJECTS = [
    {
        "dir": "robotics_manipulation",
        "title": "Robotics Manipulation",
        "algo": "ppo",
        "env_class": "RoboticsManipulationEnv",
        "action": "continuous",
        "obs_dim": 8,
        "action_dim": 3,
        "metrics": "success rate, completion time, control smoothness",
        "domain": "robot arm reaching and grasping with shaped distance reward",
    },
    {
        "dir": "autonomous_driving_decision",
        "title": "Autonomous Driving Decision",
        "algo": "ppo",
        "env_class": "DrivingDecisionEnv",
        "action": "discrete",
        "obs_dim": 6,
        "action_dim": 5,
        "metrics": "collision rate, comfort score, route progress",
        "domain": "lane keeping, speed control, collision avoidance",
    },
    {
        "dir": "recommender_rl",
        "title": "Recommender Systems RL",
        "algo": "dqn",
        "env_class": "RecommenderEnv",
        "action": "discrete",
        "obs_dim": 10,
        "action_dim": 8,
        "metrics": "CTR uplift, retention, session length",
        "domain": "session recommendation with long-term engagement reward",
    },
    {
        "dir": "financial_trading_rl",
        "title": "Financial Trading RL",
        "algo": "ppo",
        "env_class": "TradingEnv",
        "action": "discrete",
        "obs_dim": 7,
        "action_dim": 3,
        "metrics": "Sharpe ratio, max drawdown, profit factor",
        "domain": "position management over synthetic noisy market returns",
    },
    {
        "dir": "industrial_scheduling_rl",
        "title": "Industrial Scheduling RL",
        "algo": "dqn",
        "env_class": "IndustrialSchedulingEnv",
        "action": "discrete",
        "obs_dim": 9,
        "action_dim": 6,
        "metrics": "throughput, latency, utilization rate",
        "domain": "job assignment and machine utilization optimization",
    },
    {
        "dir": "rlhf_alignment_toy",
        "title": "LLM Alignment RLHF Toy",
        "algo": "ppo",
        "env_class": "RLHFAlignmentEnv",
        "action": "discrete",
        "obs_dim": 12,
        "action_dim": 6,
        "metrics": "preference win rate, reward-model score, KL drift",
        "domain": "toy response selection optimized against a preference reward model",
    },
]


BASE_SPACES = r'''
import numpy as np


class Discrete:
    def __init__(self, n: int):
        self.n = int(n)

    def sample(self):
        return int(np.random.randint(self.n))


class Box:
    def __init__(self, low, high, shape, dtype=np.float32):
        self.low = np.full(shape, low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype)
        self.shape = tuple(shape)
        self.dtype = dtype

    def sample(self):
        return np.random.uniform(self.low, self.high).astype(self.dtype)
'''


MLP = r'''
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
'''


ROLL_BUFFER = r'''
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
'''


REPLAY_BUFFER = r'''
import numpy as np


class ReplayBuffer:
    def __init__(self, obs_dim: int, capacity: int = 100_000):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.idx] = obs
        self.actions[self.idx] = int(action)
        self.rewards[self.idx] = float(reward)
        self.next_obs[self.idx] = next_obs
        self.dones[self.idx] = float(done)
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }

    def __len__(self):
        return self.size
'''


PPO_AGENT = r'''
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
'''


DQN_AGENT = r'''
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
'''


UTILS = {
    "seed.py": r'''
import os
import random
import numpy as np


def set_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
''',
    "normalization.py": r'''
import numpy as np


class RunningMeanStd:
    def __init__(self, shape, eps=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + delta**2 * self.count * batch_count / total) / total
        self.count = total

    def normalize(self, x, clip=10.0):
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -clip, clip).astype(np.float32)
''',
    "config.py": r'''
from pathlib import Path


def load_config(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)
    except Exception:
        cfg = {}
        stack = [cfg]
        indents = [0]
        for raw in text.splitlines():
            if not raw.strip() or raw.strip().startswith("#"):
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            key, value = raw.strip().split(":", 1)
            while indent < indents[-1]:
                stack.pop()
                indents.pop()
            if value.strip() == "":
                node = {}
                stack[-1][key] = node
                stack.append(node)
                indents.append(indent + 2)
            else:
                val = value.strip()
                if val.startswith("["):
                    val = [int(x.strip()) for x in val.strip("[]").split(",") if x.strip()]
                elif val.lower() in ("true", "false"):
                    val = val.lower() == "true"
                else:
                    try:
                        val = int(val)
                    except ValueError:
                        try:
                            val = float(val)
                        except ValueError:
                            val = val.strip('"')
                stack[-1][key] = val
        return cfg
''',
    "logger.py": r'''
from pathlib import Path
import csv


class CSVLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header_written = self.path.exists() and self.path.stat().st_size > 0

    def log(self, row):
        row = dict(row)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self.header_written:
                writer.writeheader()
                self.header_written = True
            writer.writerow(row)
''',
}


def env_code(p):
    name = p["env_class"]
    obs_dim = p["obs_dim"]
    action_dim = p["action_dim"]
    continuous = p["action"] == "continuous"
    if p["dir"] == "robotics_manipulation":
        body = f'''
class {name}:
    metadata = {{"render_modes": []}}

    def __init__(self, max_steps=80, seed=None):
        self.observation_space = Box(-5.0, 5.0, ({obs_dim},))
        self.action_space = Box(-1.0, 1.0, ({action_dim},))
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ee = self.rng.uniform(-1.0, 1.0, size=3)
        self.vel = np.zeros(3)
        self.target = self.rng.uniform(-1.5, 1.5, size=3)
        self.gripper = np.array([0.0])
        self.step_count = 0
        return self._obs(), {{}}

    def _obs(self):
        return np.concatenate([self.ee, self.vel, self.target - self.ee, self.gripper])[:{obs_dim}].astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.vel = 0.65 * self.vel + 0.12 * action
        self.ee = self.ee + self.vel
        self.step_count += 1
        dist = float(np.linalg.norm(self.target - self.ee))
        success = dist < 0.08
        reward = -dist - 0.02 * float(np.square(action).sum()) + (10.0 if success else 0.0)
        done = success or self.step_count >= self.max_steps
        return self._obs(), reward, done, False, {{"success": success, "distance": dist}}
'''
    elif p["dir"] == "autonomous_driving_decision":
        body = f'''
class {name}:
    def __init__(self, max_steps=120, seed=None):
        self.observation_space = Box(-10.0, 10.0, ({obs_dim},))
        self.action_space = Discrete({action_dim})
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.lane = 1.0
        self.speed = 0.45
        self.front_gap = self.rng.uniform(0.4, 1.0)
        self.target_speed = 0.7
        self.step_count = 0
        return self._obs(), {{}}

    def _obs(self):
        return np.array([self.lane, self.speed, self.front_gap, self.target_speed, np.sin(self.step_count / 10), np.cos(self.step_count / 10)], dtype=np.float32)

    def step(self, action):
        accel = [0.0, 0.06, -0.08, 0.0, 0.0][int(action)]
        lane_shift = [-1.0, 0.0, 0.0, -1.0, 1.0][int(action)]
        old_speed = self.speed
        self.speed = float(np.clip(self.speed + accel, 0.0, 1.2))
        self.lane = float(np.clip(self.lane + lane_shift, 0.0, 2.0))
        self.front_gap += self.rng.normal(0.0, 0.04) - 0.04 * self.speed
        self.step_count += 1
        collision = self.front_gap < 0.05
        comfort = -abs(self.speed - old_speed) - 0.05 * abs(lane_shift)
        reward = self.speed - abs(self.speed - self.target_speed) + comfort - (20.0 if collision else 0.0)
        done = collision or self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {{"collision": collision, "comfort": comfort}}
'''
    elif p["dir"] == "recommender_rl":
        body = f'''
class {name}:
    def __init__(self, max_steps=40, seed=None):
        self.observation_space = Box(-5.0, 5.0, ({obs_dim},))
        self.action_space = Discrete({action_dim})
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.item_emb = self.rng.normal(size=({action_dim}, {obs_dim})).astype(np.float32)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.user = self.rng.normal(size={obs_dim}).astype(np.float32)
        self.fatigue = np.zeros({action_dim}, dtype=np.float32)
        self.step_count = 0
        return self._obs(), {{}}

    def _obs(self):
        return self.user.astype(np.float32)

    def step(self, action):
        action = int(action)
        affinity = float(np.dot(self.user, self.item_emb[action]) / np.sqrt({obs_dim}))
        click_prob = 1.0 / (1.0 + np.exp(-(affinity - self.fatigue[action])))
        click = self.rng.random() < click_prob
        watch = click_prob * (1.0 - 0.2 * self.fatigue[action])
        reward = (1.0 if click else -0.05) + 0.4 * watch
        self.user = 0.9 * self.user + 0.1 * self.item_emb[action] + self.rng.normal(0, 0.03, {obs_dim})
        self.fatigue *= 0.95
        self.fatigue[action] += 0.2
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {{"click": click, "watch": watch}}
'''
    elif p["dir"] == "financial_trading_rl":
        body = f'''
class {name}:
    def __init__(self, max_steps=200, seed=None, fee=0.001):
        self.observation_space = Box(-5.0, 5.0, ({obs_dim},))
        self.action_space = Discrete({action_dim})
        self.max_steps = max_steps
        self.fee = fee
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.returns = self.rng.normal(0.0005, 0.012, self.max_steps + 20)
        self.price = 1.0
        self.position = 0
        self.equity = 1.0
        self.step_count = 5
        return self._obs(), {{}}

    def _obs(self):
        window = self.returns[self.step_count-5:self.step_count]
        return np.array([*window, self.position, self.equity - 1.0], dtype=np.float32)

    def step(self, action):
        new_position = int(action) - 1
        trade_cost = self.fee * abs(new_position - self.position)
        ret = float(self.returns[self.step_count])
        pnl = self.position * ret - trade_cost
        self.equity *= (1.0 + pnl)
        self.position = new_position
        self.step_count += 1
        drawdown_penalty = max(0.0, 0.8 - self.equity)
        reward = pnl * 100.0 - drawdown_penalty
        done = self.step_count >= self.max_steps or self.equity <= 0.5
        return self._obs(), float(reward), done, False, {{"equity": self.equity, "pnl": pnl}}
'''
    elif p["dir"] == "industrial_scheduling_rl":
        body = f'''
class {name}:
    def __init__(self, max_steps=60, seed=None):
        self.observation_space = Box(0.0, 10.0, ({obs_dim},))
        self.action_space = Discrete({action_dim})
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.machine_load = self.rng.integers(1, 5, size=3).astype(np.float32)
        self.queue = self.rng.integers(1, 6, size=3).astype(np.float32)
        self.due = self.rng.integers(3, 10, size=3).astype(np.float32)
        self.step_count = 0
        return self._obs(), {{}}

    def _obs(self):
        return np.concatenate([self.machine_load, self.queue, self.due]).astype(np.float32)

    def step(self, action):
        job = int(action) % 3
        machine = int(action) // 3
        processing = 1.0 + 0.5 * job
        valid = self.queue[job] > 0
        if valid:
            self.queue[job] -= 1
            self.machine_load[machine] += processing
        self.machine_load = np.maximum(0.0, self.machine_load - 1.0)
        self.due -= 1.0
        tardy = float(np.maximum(0.0, -self.due).sum())
        utilization = float((self.machine_load > 0).mean())
        reward = utilization - 0.1 * self.queue.sum() - 0.2 * tardy - (1.0 if not valid else 0.0)
        if self.rng.random() < 0.25:
            j = self.rng.integers(0, 3)
            self.queue[j] += 1
            self.due[j] = self.rng.integers(3, 10)
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), float(reward), done, False, {{"utilization": utilization, "tardy": tardy, "valid": valid}}
'''
    else:
        body = f'''
class {name}:
    def __init__(self, max_steps=32, seed=None):
        self.observation_space = Box(-5.0, 5.0, ({obs_dim},))
        self.action_space = Discrete({action_dim})
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.response_emb = self.rng.normal(size=({action_dim}, {obs_dim})).astype(np.float32)
        self.reset(seed=seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.prompt = self.rng.normal(size={obs_dim}).astype(np.float32)
        self.step_count = 0
        return self._obs(), {{}}

    def _obs(self):
        return self.prompt.astype(np.float32)

    def step(self, action):
        action = int(action)
        helpful = np.dot(self.prompt, self.response_emb[action]) / np.sqrt({obs_dim})
        harmless_penalty = max(0.0, self.response_emb[action, 0] - 1.0)
        kl_penalty = 0.03 * float(np.square(self.response_emb[action]).mean())
        reward = float(np.tanh(helpful) - harmless_penalty - kl_penalty)
        self.prompt = 0.85 * self.prompt + 0.15 * self.response_emb[action] + self.rng.normal(0, 0.05, {obs_dim})
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._obs(), reward, done, False, {{"preference_score": reward, "kl_penalty": kl_penalty}}
'''
    return BASE_SPACES + "\n" + body


PPO_TRAINER = r'''
import numpy as np
from pathlib import Path

from buffers.rollout_buffer import RolloutBuffer
from utils.logger import CSVLogger
from utils.normalization import RunningMeanStd


class PPOTrainer:
    def __init__(self, env, agent, cfg):
        self.env = env
        self.agent = agent
        self.cfg = cfg
        self.gamma = float(cfg["training"].get("gamma", 0.99))
        self.gae_lambda = float(cfg["training"].get("gae_lambda", 0.95))
        self.rollout_steps = int(cfg["training"].get("rollout_steps", 512))
        self.epochs = int(cfg["training"].get("update_epochs", 4))
        self.minibatch_size = int(cfg["training"].get("minibatch_size", 128))
        self.total_steps = int(cfg["training"].get("total_steps", 5000))
        self.obs_rms = RunningMeanStd(env.observation_space.shape)
        self.logger = CSVLogger(cfg["logging"].get("csv_path", "runs/train.csv"))

    def train(self, checkpoint_path):
        obs, _ = self.env.reset(seed=int(self.cfg.get("seed", 42)))
        episode_reward, episode, global_step = 0.0, 0, 0
        buffer = RolloutBuffer()
        while global_step < self.total_steps:
            buffer.clear()
            for _ in range(self.rollout_steps):
                self.obs_rms.update(np.asarray([obs]))
                norm_obs = self.obs_rms.normalize(obs)
                action, log_prob, value = self.agent.act(norm_obs)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                buffer.add(norm_obs, action, log_prob, reward, done, value)
                episode_reward += reward
                obs = next_obs
                global_step += 1
                if done:
                    self.logger.log({"step": global_step, "episode": episode, "reward": episode_reward})
                    obs, _ = self.env.reset()
                    episode_reward, episode = 0.0, episode + 1
                if global_step >= self.total_steps:
                    break
            last_norm_obs = self.obs_rms.normalize(obs)
            _, _, last_value = self.agent.act(last_norm_obs, deterministic=True)
            batch = buffer.compute(last_value, self.gamma, self.gae_lambda, self.agent.device)
            stats = self.agent.update(batch, self.epochs, self.minibatch_size)
            self.logger.log({"step": global_step, "episode": episode, **stats})
        self.agent.save(checkpoint_path)
        np.savez(str(checkpoint_path) + ".obs_rms.npz", mean=self.obs_rms.mean, var=self.obs_rms.var, count=self.obs_rms.count)
        return checkpoint_path
'''


DQN_TRAINER = r'''
import numpy as np
from pathlib import Path

from buffers.replay_buffer import ReplayBuffer
from utils.logger import CSVLogger
from utils.normalization import RunningMeanStd


class DQNTrainer:
    def __init__(self, env, agent, cfg):
        self.env = env
        self.agent = agent
        self.cfg = cfg
        self.total_steps = int(cfg["training"].get("total_steps", 5000))
        self.batch_size = int(cfg["training"].get("batch_size", 128))
        self.learning_starts = int(cfg["training"].get("learning_starts", 500))
        self.train_freq = int(cfg["training"].get("train_freq", 4))
        self.target_update_interval = int(cfg["training"].get("target_update_interval", 250))
        self.eps_start = float(cfg["training"].get("eps_start", 1.0))
        self.eps_end = float(cfg["training"].get("eps_end", 0.05))
        self.eps_decay_steps = int(cfg["training"].get("eps_decay_steps", 4000))
        self.replay = ReplayBuffer(env.observation_space.shape[0], int(cfg["training"].get("buffer_size", 100000)))
        self.obs_rms = RunningMeanStd(env.observation_space.shape)
        self.logger = CSVLogger(cfg["logging"].get("csv_path", "runs/train.csv"))

    def epsilon(self, step):
        frac = min(1.0, step / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def train(self, checkpoint_path):
        obs, _ = self.env.reset(seed=int(self.cfg.get("seed", 42)))
        episode_reward, episode = 0.0, 0
        for step in range(1, self.total_steps + 1):
            self.obs_rms.update(np.asarray([obs]))
            norm_obs = self.obs_rms.normalize(obs)
            action = self.agent.act(norm_obs, epsilon=self.epsilon(step))
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            self.obs_rms.update(np.asarray([next_obs]))
            self.replay.add(norm_obs, action, reward, self.obs_rms.normalize(next_obs), done)
            episode_reward += reward
            obs = next_obs
            if step > self.learning_starts and step % self.train_freq == 0 and len(self.replay) >= self.batch_size:
                stats = self.agent.update(self.replay, self.batch_size, self.target_update_interval)
                self.logger.log({"step": step, "episode": episode, **stats})
            if done:
                self.logger.log({"step": step, "episode": episode, "reward": episode_reward})
                obs, _ = self.env.reset()
                episode_reward, episode = 0.0, episode + 1
        self.agent.save(checkpoint_path)
        np.savez(str(checkpoint_path) + ".obs_rms.npz", mean=self.obs_rms.mean, var=self.obs_rms.var, count=self.obs_rms.count)
        return checkpoint_path
'''


EVALUATOR = r'''
import numpy as np


class Evaluator:
    def __init__(self, env, agent, obs_rms=None):
        self.env = env
        self.agent = agent
        self.obs_rms = obs_rms

    def _normalize(self, obs):
        return self.obs_rms.normalize(obs) if self.obs_rms is not None else obs

    def run(self, episodes=5):
        rewards = []
        infos = []
        for _ in range(episodes):
            obs, _ = self.env.reset()
            done = False
            total = 0.0
            last_info = {}
            while not done:
                agent_obs = self._normalize(obs)
                action, *_ = self.agent.act(agent_obs, deterministic=True) if hasattr(self.agent, "net") else (self.agent.act(agent_obs, epsilon=0.0),)
                obs, reward, terminated, truncated, last_info = self.env.step(action)
                done = terminated or truncated
                total += reward
            rewards.append(total)
            infos.append(last_info)
        return {"mean_reward": float(np.mean(rewards)), "std_reward": float(np.std(rewards)), "episodes": episodes, "last_info": infos[-1] if infos else {}}
'''


def readme(p):
    algo = "PPO clipped actor-critic" if p["algo"] == "ppo" else "DQN with replay buffer and target network"
    on_policy = "on-policy" if p["algo"] == "ppo" else "off-policy"
    model = "model-free"
    bellman = "V^pi(s)=E_pi[R(s,a)+gamma V^pi(s')]" if p["algo"] == "ppo" else "Q*(s,a)=E[R(s,a)+gamma max_a' Q*(s',a')]"
    loss = "L = E[min(r_t A_t, clip(r_t,1-eps,1+eps)A_t) - c_v(V-R)^2 + c_e H(pi)]" if p["algo"] == "ppo" else "L = Huber(Q(s,a) - (r + gamma(1-d)max_a'Q_target(s',a')))"
    update = "theta <- theta + alpha grad_theta L_PPO" if p["algo"] == "ppo" else "theta <- theta - alpha grad_theta L_DQN; periodically copy theta to target"
    return dedent(f"""
    # {p['title']}

    =================================================
    PROJECT: {p['title']}
    =================================================

    [1] Algorithm Understanding

    - Domain: {p['domain']}.
    - State space: R^{p['obs_dim']} continuous feature vector from the simulator.
    - Action space: {"R^" + str(p['action_dim']) + " bounded control" if p['action']=="continuous" else str(p['action_dim']) + " discrete actions"}.
    - Reward design: task progress minus safety/cost penalties, with terminal success or risk terms where relevant.
    - Policy/value structure: MLP policy plus value function for PPO, or MLP Q-network for DQN.
    - Learning style: {on_policy}, {model}, online interaction.

    [2] Mathematical Formulation

    MDP: M = (S, A, P, R, gamma), where S is the observation vector, A is the domain action set,
    P is the simulator transition, R is the shaped industrial objective, and gamma is configured in `configs/default.yaml`.

    Bellman equation:

    `{bellman}`

    Policy/update rule:

    `{update}`

    Loss:

    `{loss}`

    [3] System Architecture

    ```text
    {p['dir']}/
      configs/      hyperparameters
      envs/         custom Gymnasium-style environment
      agents/       PPO or DQN update logic
      models/       PyTorch MLP networks
      buffers/      rollout or replay storage
      trainers/     step loop, sampling, optimization, checkpointing
      evaluators/   deterministic evaluation
      utils/        seed, logging, normalization, config loading
      scripts/      train.py, eval.py, demo.py
      tests/        env, buffer, agent sanity tests
      main.py       CLI entry point
    ```

    Data flow: environment observation -> normalization -> agent inference -> action -> environment reward/next state -> buffer -> gradient update -> metrics/checkpoint.

    Training flow: reset env, collect transitions, compute returns or sample replay batch, update neural network with gradient clipping, log reward/loss, save checkpoint, evaluate deterministic policy.

    [4] Full Implementation

    The full runnable code is in this directory. Core implementation files:

    - `envs/domain_env.py`
    - `agents/{'ppo_agent.py' if p['algo']=='ppo' else 'dqn_agent.py'}`
    - `models/mlp.py`
    - `trainers/trainer.py`

    [5] Training Script

    ```bash
    python scripts/train.py --config configs/default.yaml
    ```

    [6] Evaluation Script

    ```bash
    python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
    ```

    [7] Experiments

    - Baseline: random policy from `scripts/demo.py`.
    - Improved: trained {algo} policy.
    - Ablations: remove observation normalization, remove reward shaping, disable gradient clipping, change network width, change gamma.
    - Expected reward curve: noisy early exploration, then monotonic trend improvement with temporary drops after policy updates.
    - Failure modes: reward hacking, distribution shift, unstable value estimates, insufficient exploration.

    [8] Notes (production issues)

    - Replace toy env with MuJoCo/CARLA/online logs only behind the `envs/` interface.
    - Keep action safety shields outside the learned policy for safety-critical deployment.
    - Track {p['metrics']} and not only episode reward.
    - Use deterministic seeds for regression tests and randomized seeds for robustness tests.
    """).strip() + "\n"


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(text).lstrip(), encoding="utf-8", newline="\n")


def generate_project(p):
    base = ROOT / p["dir"]
    for d in ["configs", "envs", "agents", "models", "buffers", "trainers", "evaluators", "utils", "scripts", "tests", "checkpoints", "runs"]:
        (base / d).mkdir(parents=True, exist_ok=True)
    for d in ["envs", "agents", "models", "buffers", "trainers", "evaluators", "utils"]:
        write(base / d / "__init__.py", "")

    write(base / "configs" / "default.yaml", f"""
    seed: 42
    device: cpu
    env:
      max_steps: {80 if p['dir']=='robotics_manipulation' else 120}
    agent:
      learning_rate: {0.0003 if p['algo']=='ppo' else 0.001}
      hidden_sizes: [128, 128]
      max_grad_norm: {0.5 if p['algo']=='ppo' else 10.0}
      {'clip_coef: 0.2\n      value_coef: 0.5\n      entropy_coef: 0.01' if p['algo']=='ppo' else 'gamma: 0.99'}
    training:
      total_steps: 3000
      gamma: 0.99
      {'gae_lambda: 0.95\n      rollout_steps: 512\n      update_epochs: 4\n      minibatch_size: 128' if p['algo']=='ppo' else 'buffer_size: 50000\n      batch_size: 128\n      learning_starts: 200\n      train_freq: 4\n      target_update_interval: 200\n      eps_start: 1.0\n      eps_end: 0.05\n      eps_decay_steps: 2500'}
    logging:
      csv_path: runs/train.csv
    checkpoint: checkpoints/latest.pt
    evaluation:
      episodes: 5
    """)
    write(base / "envs" / "domain_env.py", env_code(p))
    write(base / "models" / "mlp.py", MLP)
    write(base / "buffers" / "rollout_buffer.py", ROLL_BUFFER)
    write(base / "buffers" / "replay_buffer.py", REPLAY_BUFFER)
    write(base / "agents" / ("ppo_agent.py" if p["algo"] == "ppo" else "dqn_agent.py"), PPO_AGENT if p["algo"] == "ppo" else DQN_AGENT)
    write(base / "trainers" / "trainer.py", PPO_TRAINER if p["algo"] == "ppo" else DQN_TRAINER)
    write(base / "evaluators" / "evaluator.py", EVALUATOR)
    for name, text in UTILS.items():
        write(base / "utils" / name, text)
    env_import = f"from envs.domain_env import {p['env_class']}"
    agent_import = "from agents.ppo_agent import PPOAgent" if p["algo"] == "ppo" else "from agents.dqn_agent import DQNAgent"
    trainer_import = "from trainers.trainer import PPOTrainer" if p["algo"] == "ppo" else "from trainers.trainer import DQNTrainer"
    agent_ctor = f"PPOAgent(env.observation_space.shape[0], {p['action_dim']}, {str(p['action']=='continuous')}, cfg['agent'] | {{'device': cfg.get('device', 'cpu')}})" if p["algo"] == "ppo" else f"DQNAgent(env.observation_space.shape[0], {p['action_dim']}, cfg['agent'] | {{'device': cfg.get('device', 'cpu')}})"
    trainer_ctor = "PPOTrainer" if p["algo"] == "ppo" else "DQNTrainer"
    write(base / "scripts" / "train.py", f"""
    import argparse
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    {env_import}
    {agent_import}
    {trainer_import}
    from utils.config import load_config
    from utils.seed import set_seed


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/default.yaml")
        args = parser.parse_args()
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / args.config)
        set_seed(int(cfg.get("seed", 42)))
        env = {p['env_class']}(max_steps=int(cfg["env"].get("max_steps", 100)), seed=int(cfg.get("seed", 42)))
        agent = {agent_ctor}
        trainer = {trainer_ctor}(env, agent, cfg)
        ckpt = trainer.train(root / cfg.get("checkpoint", "checkpoints/latest.pt"))
        print(f"saved checkpoint: {{ckpt}}")


    if __name__ == "__main__":
        main()
    """)
    write(base / "scripts" / "eval.py", f"""
    import argparse
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    {env_import}
    {agent_import}
    from evaluators.evaluator import Evaluator
    from utils.config import load_config
    from utils.normalization import RunningMeanStd
    from utils.seed import set_seed
    import numpy as np


    def main():
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/default.yaml")
        parser.add_argument("--checkpoint", default=None)
        args = parser.parse_args()
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / args.config)
        set_seed(int(cfg.get("seed", 42)))
        env = {p['env_class']}(max_steps=int(cfg["env"].get("max_steps", 100)), seed=int(cfg.get("seed", 42)))
        agent = {agent_ctor}
        ckpt = Path(args.checkpoint) if args.checkpoint else root / cfg.get("checkpoint", "checkpoints/latest.pt")
        agent.load(ckpt)
        obs_rms = None
        norm_path = Path(str(ckpt) + ".obs_rms.npz")
        if norm_path.exists():
            payload = np.load(norm_path)
            obs_rms = RunningMeanStd(env.observation_space.shape)
            obs_rms.mean = payload["mean"]
            obs_rms.var = payload["var"]
            obs_rms.count = float(payload["count"])
        result = Evaluator(env, agent, obs_rms=obs_rms).run(int(cfg["evaluation"].get("episodes", 5)))
        print(result)


    if __name__ == "__main__":
        main()
    """)
    write(base / "scripts" / "demo.py", f"""
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from envs.domain_env import {p['env_class']}


    def main():
        env = {p['env_class']}(seed=0)
        obs, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        print({{"random_episode_reward": round(total, 3), "last_info": info}})


    if __name__ == "__main__":
        main()
    """)
    write(base / "main.py", """
    from scripts.train import main


    if __name__ == "__main__":
        main()
    """)
    write(base / "tests" / "test_env.py", f"""
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from envs.domain_env import {p['env_class']}


    def test_env_step():
        env = {p['env_class']}(seed=123)
        obs, _ = env.reset()
        assert obs.shape == env.observation_space.shape
        next_obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert next_obs.shape == env.observation_space.shape
        assert isinstance(float(reward), float)
        assert isinstance(info, dict)
    """)
    write(base / "tests" / "test_buffer.py", """
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from buffers.replay_buffer import ReplayBuffer


    def test_replay_buffer_sample():
        rb = ReplayBuffer(obs_dim=3, capacity=10)
        for i in range(5):
            rb.add(np.ones(3) * i, 1, 0.5, np.ones(3) * (i + 1), False)
        batch = rb.sample(4)
        assert batch["obs"].shape == (4, 3)
        assert len(rb) == 5
    """)
    write(base / "tests" / "test_agent.py", f"""
    import importlib.util
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from envs.domain_env import {p['env_class']}


    def test_agent_action_when_torch_available():
        if importlib.util.find_spec("torch") is None:
            return
        env = {p['env_class']}(seed=7)
        obs, _ = env.reset()
        {'from agents.ppo_agent import PPOAgent\n        agent = PPOAgent(env.observation_space.shape[0], ' + str(p['action_dim']) + ', ' + str(p['action']=='continuous') + ', {"device": "cpu"})\n        action, _, _ = agent.act(obs)' if p['algo']=='ppo' else 'from agents.dqn_agent import DQNAgent\n        agent = DQNAgent(env.observation_space.shape[0], ' + str(p['action_dim']) + ', {"device": "cpu"})\n        action = agent.act(obs, epsilon=0.0)'}
        env.step(action)
    """)
    write(base / "README.md", readme(p))


def main():
    write(ROOT / "requirements.txt", """
    numpy>=1.24
    torch>=2.2
    PyYAML>=6.0
    pytest>=8.0
    tensorboard>=2.14
    """)
    write(ROOT / "RUN_ALL.md", """
    # RL Industrial Applications Workspace

    Generated from `rl_industrial_applications.md`.

    Projects:
    - robotics_manipulation
    - autonomous_driving_decision
    - recommender_rl
    - financial_trading_rl
    - industrial_scheduling_rl
    - rlhf_alignment_toy

    Quick smoke demo:

    ```bash
    python <project>/scripts/demo.py
    ```

    Training:

    ```bash
    cd <project>
    python scripts/train.py --config configs/default.yaml
    python scripts/eval.py --checkpoint checkpoints/latest.pt
    ```

    Install dependencies:

    ```bash
    pip install -r requirements.txt
    ```
    """)
    for p in PROJECTS:
        generate_project(p)


if __name__ == "__main__":
    main()
