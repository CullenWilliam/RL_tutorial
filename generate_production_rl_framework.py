from __future__ import annotations

"""Simple English notes for `generate_production_rl_framework.py`."""

from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent / "production_rl_framework"


def write(rel: str, text: str) -> None:
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(text).lstrip(), encoding="utf-8", newline="\n")


def main() -> None:
    for pkg in [
        "prl",
        "prl/agents",
        "prl/algorithms",
        "prl/buffers",
        "prl/environments",
        "prl/evaluators",
        "prl/experiment",
        "prl/multi_agent",
        "prl/networks",
        "prl/offline",
        "prl/trainers",
        "prl/utils",
    ]:
        write(f"{pkg}/__init__.py", "")

    write("pyproject.toml", r'''
    [build-system]
    requires = ["setuptools>=69", "wheel"]
    build-backend = "setuptools.build_meta"

    [project]
    name = "production-rl-framework"
    version = "0.1.0"
    description = "Production-ready reinforcement learning framework for research and large-scale training."
    requires-python = ">=3.12"
    dependencies = [
      "torch>=2.2",
      "gymnasium>=0.29",
      "hydra-core>=1.3",
      "omegaconf>=2.3",
      "numpy>=1.26",
      "tensorboard>=2.16",
      "wandb>=0.16",
      "mlflow>=2.10",
      "opencv-python>=4.9",
      "rich>=13.7",
    ]

    [project.optional-dependencies]
    distributed = ["ray[default]>=2.9"]
    dev = ["pytest>=8", "pytest-cov>=5", "mypy>=1.9", "ruff>=0.4"]

    [tool.setuptools.packages.find]
    include = ["prl*"]

    [tool.ruff]
    line-length = 100
    target-version = "py312"

    [tool.ruff.lint]
    select = ["E", "F", "I", "B", "UP", "SIM", "ANN"]
    ignore = ["ANN101", "ANN102"]

    [tool.mypy]
    python_version = "3.12"
    strict = true
    warn_unreachable = true
    ignore_missing_imports = true

    [tool.pytest.ini_options]
    addopts = "--cov=prl --cov-report=term-missing --cov-fail-under=80"
    testpaths = ["tests"]
    ''')

    write("requirements.txt", r'''
    torch>=2.2
    gymnasium>=0.29
    hydra-core>=1.3
    omegaconf>=2.3
    numpy>=1.26
    tensorboard>=2.16
    wandb>=0.16
    mlflow>=2.10
    opencv-python>=4.9
    rich>=13.7
    pytest>=8
    pytest-cov>=5
    mypy>=1.9
    ruff>=0.4
    ''')

    write("configs/config.yaml", r'''
    defaults:
      - algorithm: ppo
      - environment: cartpole
      - trainer: default
      - logging: default
      - _self_

    seed: 42
    device: auto
    experiment_name: production_rl
    output_dir: outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}
    ''')

    write("configs/algorithm/ppo.yaml", r'''
    name: ppo
    gamma: 0.99
    gae_lambda: 0.95
    learning_rate: 3e-4
    rollout_steps: 2048
    minibatch_size: 256
    update_epochs: 10
    clip_coef: 0.2
    value_coef: 0.5
    entropy_coef: 0.01
    max_grad_norm: 0.5
    mixed_precision: false
    network:
      hidden_sizes: [256, 256]
    ''')

    write("configs/algorithm/dqn.yaml", r'''
    name: dqn
    gamma: 0.99
    learning_rate: 1e-4
    batch_size: 256
    buffer_size: 1000000
    learning_starts: 10000
    train_frequency: 4
    target_update_interval: 1000
    epsilon_start: 1.0
    epsilon_end: 0.05
    epsilon_decay_steps: 250000
    double_dqn: true
    dueling: true
    prioritized_replay: true
    n_step: 3
    max_grad_norm: 10.0
    network:
      hidden_sizes: [256, 256]
    ''')

    write("configs/algorithm/sac.yaml", r'''
    name: sac
    gamma: 0.99
    tau: 0.005
    learning_rate: 3e-4
    batch_size: 256
    buffer_size: 1000000
    alpha: 0.2
    automatic_entropy_tuning: true
    target_entropy: auto
    max_grad_norm: 10.0
    network:
      hidden_sizes: [256, 256]
    ''')

    write("configs/algorithm/td3.yaml", r'''
    name: td3
    gamma: 0.99
    tau: 0.005
    learning_rate: 3e-4
    batch_size: 256
    buffer_size: 1000000
    policy_delay: 2
    target_policy_noise: 0.2
    target_noise_clip: 0.5
    exploration_noise: 0.1
    max_grad_norm: 10.0
    network:
      hidden_sizes: [256, 256]
    ''')

    write("configs/environment/cartpole.yaml", r'''
    id: CartPole-v1
    backend: gymnasium
    vectorized: false
    num_envs: 1
    max_episode_steps: null
    record_video: false
    ''')

    write("configs/trainer/default.yaml", r'''
    total_timesteps: 1000000
    eval_interval: 10000
    checkpoint_interval: 50000
    resume_from: null
    export_onnx: false
    distributed:
      enabled: false
      backend: nccl
      ddp: false
      actor_learner: false
      ray: false
    ''')

    write("configs/logging/default.yaml", r'''
    tensorboard: true
    wandb:
      enabled: false
      project: production-rl
      entity: null
    mlflow:
      enabled: false
      tracking_uri: null
      experiment: production-rl
    log_interval: 1000
    ''')

    write("prl/utils/types.py", r'''
    from __future__ import annotations

    from dataclasses import dataclass
    from typing import Any

    import numpy as np
    import numpy.typing as npt

    Array = npt.NDArray[np.float32]


    @dataclass(slots=True)
    class Transition:
        obs: Array
        action: npt.NDArray[Any] | int | float
        reward: float
        next_obs: Array
        terminated: bool
        truncated: bool
        info: dict[str, Any]

        @property
        def done(self) -> bool:
            return self.terminated or self.truncated


    @dataclass(slots=True)
    class Batch:
        obs: Any
        actions: Any
        rewards: Any
        next_obs: Any
        dones: Any
        weights: Any | None = None
        indices: Any | None = None
    ''')

    write("prl/utils/seed.py", r'''
    from __future__ import annotations

    import os
    import random

    import numpy as np
    import torch


    def seed_everything(seed: int, deterministic: bool = True) -> None:
        random.seed(seed)
        np.random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(False)
    ''')

    write("prl/utils/device.py", r'''
    from __future__ import annotations

    import torch


    def resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)
    ''')

    write("prl/utils/checkpoint.py", r'''
    from __future__ import annotations

    from pathlib import Path
    from typing import Any

    import torch


    def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(target)


    def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        payload = torch.load(Path(path), map_location=map_location)
        if not isinstance(payload, dict):
            raise TypeError("checkpoint payload must be a dictionary")
        return payload
    ''')

    write("prl/experiment/logger.py", r'''
    from __future__ import annotations

    from pathlib import Path
    from typing import Any

    from torch.utils.tensorboard import SummaryWriter


    class ExperimentLogger:
        def __init__(self, run_dir: str | Path, cfg: Any):
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.tb = SummaryWriter(self.run_dir / "tensorboard") if cfg.logging.tensorboard else None
            self.wandb = None
            self.mlflow = None
            if cfg.logging.wandb.enabled:
                import wandb

                self.wandb = wandb.init(
                    project=cfg.logging.wandb.project,
                    entity=cfg.logging.wandb.entity,
                    config=dict(cfg),
                    dir=str(self.run_dir),
                )
            if cfg.logging.mlflow.enabled:
                import mlflow

                self.mlflow = mlflow
                if cfg.logging.mlflow.tracking_uri:
                    mlflow.set_tracking_uri(cfg.logging.mlflow.tracking_uri)
                mlflow.set_experiment(cfg.logging.mlflow.experiment)
                mlflow.start_run(run_name=cfg.experiment_name)

        def log_metrics(self, metrics: dict[str, float], step: int) -> None:
            if self.tb:
                for key, value in metrics.items():
                    self.tb.add_scalar(key, value, step)
            if self.wandb:
                self.wandb.log(metrics | {"step": step})
            if self.mlflow:
                for key, value in metrics.items():
                    self.mlflow.log_metric(key, value, step=step)

        def close(self) -> None:
            if self.tb:
                self.tb.close()
            if self.wandb:
                self.wandb.finish()
            if self.mlflow:
                self.mlflow.end_run()
    ''')

    write("prl/environments/base.py", r'''
    from __future__ import annotations

    from abc import ABC, abstractmethod
    from typing import Any


    class BaseEnv(ABC):
        observation_space: Any
        action_space: Any

        @abstractmethod
        def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
            raise NotImplementedError

        @abstractmethod
        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            raise NotImplementedError

        def render(self) -> Any:
            return None

        def close(self) -> None:
            return None
    ''')

    write("prl/environments/adapters.py", r'''
    from __future__ import annotations

    from typing import Any

    from prl.environments.base import BaseEnv


    class GymnasiumAdapter(BaseEnv):
        def __init__(self, env_id: str, **kwargs: Any):
            import gymnasium as gym

            self.env = gym.make(env_id, **kwargs)
            self.observation_space = self.env.observation_space
            self.action_space = self.env.action_space

        def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
            return self.env.reset(seed=seed)

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            return self.env.step(action)

        def render(self) -> Any:
            return self.env.render()

        def close(self) -> None:
            self.env.close()


    class PettingZooAdapter(BaseEnv):
        def __init__(self, env: Any):
            self.env = env
            self.observation_space = env.observation_space
            self.action_space = env.action_space

        def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
            self.env.reset(seed=seed)
            return self.env.observe(self.env.agent_selection), {}

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            agent = self.env.agent_selection
            self.env.step(action)
            obs = self.env.observe(self.env.agent_selection)
            reward = float(self.env.rewards.get(agent, 0.0))
            term = bool(self.env.terminations.get(agent, False))
            trunc = bool(self.env.truncations.get(agent, False))
            return obs, reward, term, trunc, {}


    class IsaacGymAdapter(BaseEnv):
        def __init__(self, task: Any):
            self.task = task
            self.observation_space = task.observation_space
            self.action_space = task.action_space

        def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
            return self.task.reset(), {"seed": seed}

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            obs, reward, done, info = self.task.step(action)
            return obs, float(reward), bool(done), False, info


    class CarlaAdapter(BaseEnv):
        def __init__(self, scenario: Any):
            self.scenario = scenario
            self.observation_space = scenario.observation_space
            self.action_space = scenario.action_space

        def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
            return self.scenario.reset(seed=seed)

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            return self.scenario.step(action)


    def make_env(cfg: Any) -> BaseEnv:
        if cfg.backend in {"gymnasium", "gym"}:
            return GymnasiumAdapter(cfg.id)
        raise ValueError(f"unsupported environment backend: {cfg.backend}")
    ''')

    write("prl/buffers/sum_tree.py", r'''
    from __future__ import annotations

    import numpy as np


    class SumTree:
        def __init__(self, capacity: int):
            if capacity <= 0:
                raise ValueError("capacity must be positive")
            self.capacity = int(capacity)
            self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)

        @property
        def total(self) -> float:
            return float(self.tree[0])

        def update(self, index: int, priority: float) -> None:
            tree_index = index + self.capacity - 1
            delta = priority - self.tree[tree_index]
            self.tree[tree_index] = priority
            while tree_index != 0:
                tree_index = (tree_index - 1) // 2
                self.tree[tree_index] += delta

        def find_prefixsum_idx(self, mass: float) -> int:
            idx = 0
            while idx < self.capacity - 1:
                left = 2 * idx + 1
                if mass <= self.tree[left]:
                    idx = left
                else:
                    mass -= self.tree[left]
                    idx = left + 1
            return idx - self.capacity + 1
    ''')

    write("prl/buffers/replay.py", r'''
    from __future__ import annotations

    from collections import deque
    from pathlib import Path
    from typing import Any

    import numpy as np

    from prl.buffers.sum_tree import SumTree
    from prl.utils.types import Batch


    class ReplayBuffer:
        def __init__(self, obs_shape: tuple[int, ...], action_shape: tuple[int, ...] | tuple[()], capacity: int):
            self.capacity = int(capacity)
            self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
            self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
            self.actions = np.zeros((capacity, *action_shape), dtype=np.float32)
            self.rewards = np.zeros(capacity, dtype=np.float32)
            self.dones = np.zeros(capacity, dtype=np.float32)
            self.pos = 0
            self.size = 0

        def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
            self.obs[self.pos] = obs
            self.actions[self.pos] = action
            self.rewards[self.pos] = reward
            self.next_obs[self.pos] = next_obs
            self.dones[self.pos] = float(done)
            self.pos = (self.pos + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

        def sample(self, batch_size: int) -> Batch:
            idx = np.random.randint(0, self.size, size=batch_size)
            return Batch(self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx])

        def save(self, path: str | Path) -> None:
            np.savez_compressed(path, obs=self.obs, actions=self.actions, rewards=self.rewards, next_obs=self.next_obs, dones=self.dones, pos=self.pos, size=self.size)

        def load(self, path: str | Path) -> None:
            payload = np.load(path)
            self.obs[:] = payload["obs"]
            self.actions[:] = payload["actions"]
            self.rewards[:] = payload["rewards"]
            self.next_obs[:] = payload["next_obs"]
            self.dones[:] = payload["dones"]
            self.pos = int(payload["pos"])
            self.size = int(payload["size"])

        def __len__(self) -> int:
            return self.size


    class PrioritizedReplayBuffer(ReplayBuffer):
        def __init__(self, obs_shape: tuple[int, ...], action_shape: tuple[int, ...] | tuple[()], capacity: int, alpha: float = 0.6, beta: float = 0.4, eps: float = 1e-6):
            super().__init__(obs_shape, action_shape, capacity)
            self.alpha = alpha
            self.beta = beta
            self.eps = eps
            self.max_priority = 1.0
            self.tree = SumTree(capacity)

        def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
            idx = self.pos
            super().add(obs, action, reward, next_obs, done)
            self.tree.update(idx, self.max_priority**self.alpha)

        def sample(self, batch_size: int) -> Batch:
            indices = np.zeros(batch_size, dtype=np.int64)
            priorities = np.zeros(batch_size, dtype=np.float32)
            segment = self.tree.total / batch_size
            for i in range(batch_size):
                mass = np.random.uniform(segment * i, segment * (i + 1))
                idx = self.tree.find_prefixsum_idx(mass)
                indices[i] = idx
                priorities[i] = self.tree.tree[idx + self.capacity - 1]
            probs = priorities / max(self.tree.total, self.eps)
            weights = (self.size * probs) ** (-self.beta)
            weights /= weights.max() + self.eps
            return Batch(self.obs[indices], self.actions[indices], self.rewards[indices], self.next_obs[indices], self.dones[indices], weights, indices)

        def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
            for idx, priority in zip(indices, priorities, strict=False):
                priority = float(abs(priority) + self.eps)
                self.max_priority = max(self.max_priority, priority)
                self.tree.update(int(idx), priority**self.alpha)


    class NStepReplayBuffer:
        def __init__(self, base: ReplayBuffer, n_step: int, gamma: float):
            self.base = base
            self.n_step = int(n_step)
            self.gamma = float(gamma)
            self.queue: deque[tuple[Any, Any, float, Any, bool]] = deque(maxlen=n_step)

        def add(self, obs: Any, action: Any, reward: float, next_obs: Any, done: bool) -> None:
            self.queue.append((obs, action, reward, next_obs, done))
            if len(self.queue) < self.n_step and not done:
                return
            ret = 0.0
            final_next = next_obs
            final_done = done
            for i, (_, _, r, nobs, d) in enumerate(self.queue):
                ret += (self.gamma**i) * r
                final_next = nobs
                final_done = d
                if d:
                    break
            first_obs, first_action, *_ = self.queue[0]
            self.base.add(first_obs, first_action, ret, final_next, final_done)
            if done:
                self.queue.clear()

        def sample(self, batch_size: int) -> Batch:
            return self.base.sample(batch_size)

        def __len__(self) -> int:
            return len(self.base)
    ''')

    write("prl/networks/encoders.py", r'''
    from __future__ import annotations

    import torch
    from torch import nn


    class MLP(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, hidden_sizes: list[int] | tuple[int, ...], activation: type[nn.Module] = nn.ReLU):
            super().__init__()
            layers: list[nn.Module] = []
            last = input_dim
            for hidden in hidden_sizes:
                layers.extend([nn.Linear(last, hidden), activation()])
                last = hidden
            layers.append(nn.Linear(last, output_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class CNNEncoder(nn.Module):
        def __init__(self, in_channels: int, feature_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
                nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(64, feature_dim), nn.ReLU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class ResidualBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.block = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x + self.block(x))


    class ResNetEncoder(nn.Module):
        def __init__(self, in_channels: int, feature_dim: int, channels: int = 64, blocks: int = 4):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(in_channels, channels, 3, padding=1), nn.ReLU())
            self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(channels, feature_dim), nn.ReLU())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.blocks(self.stem(x)))


    class TransformerEncoder(nn.Module):
        def __init__(self, input_dim: int, feature_dim: int, nhead: int = 4, layers: int = 2):
            super().__init__()
            self.proj = nn.Linear(input_dim, feature_dim)
            layer = nn.TransformerEncoderLayer(feature_dim, nhead, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.encoder(self.proj(x)).mean(dim=1)


    class RecurrentEncoder(nn.Module):
        def __init__(self, input_dim: int, feature_dim: int, kind: str = "lstm"):
            super().__init__()
            rnn_cls = nn.LSTM if kind == "lstm" else nn.GRU
            self.rnn = rnn_cls(input_dim, feature_dim, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, hidden = self.rnn(x)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            return hidden[-1]
    ''')

    write("prl/networks/heads.py", r'''
    from __future__ import annotations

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
    ''')

    write("prl/algorithms/base.py", r'''
    from __future__ import annotations

    from abc import ABC, abstractmethod
    from typing import Any


    class Algorithm(ABC):
        @abstractmethod
        def act(self, obs: Any, deterministic: bool = False) -> Any:
            raise NotImplementedError

        @abstractmethod
        def update(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError

        @abstractmethod
        def state_dict(self) -> dict[str, Any]:
            raise NotImplementedError

        @abstractmethod
        def load_state_dict(self, state: dict[str, Any]) -> None:
            raise NotImplementedError
    ''')

    write("prl/algorithms/registry.py", r'''
    from __future__ import annotations

    from typing import Any, Protocol

    import torch


    class AlgorithmFactory(Protocol):
        def __call__(
            self,
            obs_dim: int,
            action_dim: int,
            continuous: bool,
            cfg: Any,
            device: torch.device,
        ) -> Any: ...


    _REGISTRY: dict[str, AlgorithmFactory] = {}


    def register_algorithm(name: str, factory: AlgorithmFactory) -> None:
        key = name.lower()
        if key in _REGISTRY:
            raise KeyError(f"algorithm already registered: {name}")
        _REGISTRY[key] = factory


    def build_algorithm(
        name: str,
        obs_dim: int,
        action_dim: int,
        continuous: bool,
        cfg: Any,
        device: torch.device,
    ) -> Any:
        key = name.lower()
        if key not in _REGISTRY:
            available = ", ".join(sorted(_REGISTRY))
            raise ValueError(f"unknown algorithm {name!r}; available: {available}")
        return _REGISTRY[key](obs_dim, action_dim, continuous, cfg, device)


    def registered_algorithms() -> tuple[str, ...]:
        return tuple(sorted(_REGISTRY))


    def _dqn_factory(obs_dim: int, action_dim: int, continuous: bool, cfg: Any, device: torch.device) -> Any:
        if continuous:
            raise ValueError("DQN requires a discrete action space")
        from prl.algorithms.dqn import DQN

        return DQN(obs_dim, action_dim, cfg, device)


    def _ppo_factory(obs_dim: int, action_dim: int, continuous: bool, cfg: Any, device: torch.device) -> Any:
        from prl.algorithms.ppo import PPO

        return PPO(obs_dim, action_dim, continuous, cfg, device)


    def _sac_factory(obs_dim: int, action_dim: int, continuous: bool, cfg: Any, device: torch.device) -> Any:
        if not continuous:
            raise ValueError("SAC implementation expects a continuous action space")
        from prl.algorithms.sac import SAC

        return SAC(obs_dim, action_dim, cfg, device)


    def _td3_factory(obs_dim: int, action_dim: int, continuous: bool, cfg: Any, device: torch.device) -> Any:
        if not continuous:
            raise ValueError("TD3 implementation expects a continuous action space")
        from prl.algorithms.td3 import TD3

        return TD3(obs_dim, action_dim, cfg, device)


    register_algorithm("dqn", _dqn_factory)
    register_algorithm("ppo", _ppo_factory)
    register_algorithm("sac", _sac_factory)
    register_algorithm("td3", _td3_factory)
    ''')

    write("prl/algorithms/__init__.py", r'''
    from prl.algorithms.registry import build_algorithm, register_algorithm, registered_algorithms

    __all__ = ["build_algorithm", "register_algorithm", "registered_algorithms"]
    ''')

    write("prl/agents/registry.py", r'''
    from __future__ import annotations

    from prl.algorithms.registry import build_algorithm, register_algorithm, registered_algorithms

    __all__ = ["build_algorithm", "register_algorithm", "registered_algorithms"]
    ''')

    write("prl/algorithms/dqn.py", r'''
    from __future__ import annotations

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
    ''')

    write("prl/algorithms/ppo.py", r'''
    from __future__ import annotations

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
    ''')

    write("prl/algorithms/sac.py", r'''
    from __future__ import annotations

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
    ''')

    write("prl/algorithms/td3.py", r'''
    from __future__ import annotations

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
    ''')

    write("prl/trainers/rollout.py", r'''
    from __future__ import annotations

    import numpy as np
    import torch


    class PPORolloutBuffer:
        def __init__(self, device: torch.device):
            self.device = device
            self.data: list[tuple] = []

        def add(self, obs, action, log_prob: float, reward: float, done: bool, value: float) -> None:
            self.data.append((np.asarray(obs, dtype=np.float32), np.asarray(action), log_prob, reward, done, value))

        def compute(self, last_value: float, gamma: float, gae_lambda: float):
            obs, actions, logp, rewards, dones, values = zip(*self.data, strict=True)
            vals = list(values) + [last_value]
            adv = np.zeros(len(rewards), dtype=np.float32)
            gae = 0.0
            for t in reversed(range(len(rewards))):
                mask = 1.0 - float(dones[t])
                delta = rewards[t] + gamma * vals[t + 1] * mask - vals[t]
                gae = delta + gamma * gae_lambda * mask * gae
                adv[t] = gae
            returns = adv + np.asarray(values, dtype=np.float32)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            actions_arr = np.asarray(actions)
            action_dtype = torch.float32 if actions_arr.dtype.kind == "f" else torch.long
            return (
                torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device),
                torch.as_tensor(actions_arr, dtype=action_dtype, device=self.device),
                torch.as_tensor(logp, dtype=torch.float32, device=self.device),
                torch.as_tensor(returns, dtype=torch.float32, device=self.device),
                torch.as_tensor(adv, dtype=torch.float32, device=self.device),
            )

        def clear(self) -> None:
            self.data.clear()
    ''')

    write("prl/trainers/trainer.py", r'''
    from __future__ import annotations

    from pathlib import Path
    from typing import Any

    import numpy as np
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    from prl.algorithms.registry import build_algorithm
    from prl.buffers.replay import NStepReplayBuffer, PrioritizedReplayBuffer, ReplayBuffer
    from prl.environments.adapters import make_env
    from prl.experiment.logger import ExperimentLogger
    from prl.trainers.rollout import PPORolloutBuffer
    from prl.utils.checkpoint import load_checkpoint, save_checkpoint
    from prl.utils.device import resolve_device
    from prl.utils.seed import seed_everything


    class Trainer:
        def __init__(self, cfg: Any):
            self.cfg = cfg
            seed_everything(int(cfg.seed))
            self.device = resolve_device(str(cfg.device))
            self.env = make_env(cfg.environment)
            self.eval_env = make_env(cfg.environment)
            self.global_step = 0
            self.logger = ExperimentLogger(cfg.output_dir, cfg)
            self.algorithm = self._build_algorithm()
            if cfg.trainer.distributed.ddp and hasattr(self.algorithm, "net"):
                self.algorithm.net = DDP(self.algorithm.net)

        def _obs_dim(self) -> int:
            return int(np.prod(self.env.observation_space.shape))

        def _action_info(self) -> tuple[int, bool]:
            if hasattr(self.env.action_space, "n"):
                return int(self.env.action_space.n), False
            return int(np.prod(self.env.action_space.shape)), True

        def _build_algorithm(self):
            obs_dim = self._obs_dim()
            action_dim, continuous = self._action_info()
            return build_algorithm(str(self.cfg.algorithm.name), obs_dim, action_dim, continuous, self.cfg.algorithm, self.device)

        def train(self) -> None:
            if self.cfg.trainer.resume_from:
                self.resume(self.cfg.trainer.resume_from)
            name = str(self.cfg.algorithm.name).lower()
            if name == "ppo":
                self._train_ppo()
            else:
                self._train_off_policy()
            self.logger.close()

        def _train_ppo(self) -> None:
            obs, _ = self.env.reset(seed=int(self.cfg.seed))
            rollout = PPORolloutBuffer(self.device)
            episode_reward = 0.0
            while self.global_step < int(self.cfg.trainer.total_timesteps):
                rollout.clear()
                for _ in range(int(self.cfg.algorithm.rollout_steps)):
                    flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1)
                    action, logp, value, _ = self.algorithm.act(flat_obs)
                    next_obs, reward, terminated, truncated, _ = self.env.step(action)
                    done = terminated or truncated
                    rollout.add(flat_obs, action, logp, reward, done, value)
                    episode_reward += reward
                    self.global_step += 1
                    obs = next_obs
                    if done:
                        self.logger.log_metrics({"train/episode_reward": float(episode_reward)}, self.global_step)
                        obs, _ = self.env.reset()
                        episode_reward = 0.0
                    if self.global_step >= int(self.cfg.trainer.total_timesteps):
                        break
                _, _, last_value, _ = self.algorithm.act(np.asarray(obs, dtype=np.float32).reshape(-1), deterministic=True)
                batch = rollout.compute(last_value, float(self.cfg.algorithm.gamma), float(self.cfg.algorithm.gae_lambda))
                self.logger.log_metrics(self.algorithm.update(batch), self.global_step)
                self._maybe_eval_and_checkpoint()

        def _train_off_policy(self) -> None:
            action_dim, continuous = self._action_info()
            action_shape = (action_dim,) if continuous else tuple()
            base = PrioritizedReplayBuffer(self.env.observation_space.shape, action_shape, int(self.cfg.algorithm.buffer_size)) if getattr(self.cfg.algorithm, "prioritized_replay", False) else ReplayBuffer(self.env.observation_space.shape, action_shape, int(self.cfg.algorithm.buffer_size))
            replay = NStepReplayBuffer(base, int(getattr(self.cfg.algorithm, "n_step", 1)), float(self.cfg.algorithm.gamma))
            obs, _ = self.env.reset(seed=int(self.cfg.seed))
            episode_reward = 0.0
            while self.global_step < int(self.cfg.trainer.total_timesteps):
                epsilon = self._epsilon()
                flat_obs = np.asarray(obs, dtype=np.float32)
                if str(self.cfg.algorithm.name).lower() == "dqn":
                    action = self.algorithm.act(flat_obs, epsilon=epsilon)
                else:
                    action = self.algorithm.act(flat_obs)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                replay.add(flat_obs, action, reward, np.asarray(next_obs, dtype=np.float32), done)
                obs = next_obs
                episode_reward += reward
                self.global_step += 1
                if done:
                    self.logger.log_metrics({"train/episode_reward": float(episode_reward)}, self.global_step)
                    obs, _ = self.env.reset()
                    episode_reward = 0.0
                if self.global_step > int(getattr(self.cfg.algorithm, "learning_starts", 1000)) and len(replay) >= int(self.cfg.algorithm.batch_size):
                    batch = replay.sample(int(self.cfg.algorithm.batch_size))
                    stats = self.algorithm.update(batch)
                    self.logger.log_metrics(stats, self.global_step)
                    if hasattr(self.algorithm, "sync_target") and self.global_step % int(self.cfg.algorithm.target_update_interval) == 0:
                        self.algorithm.sync_target()
                self._maybe_eval_and_checkpoint()

        def _epsilon(self) -> float:
            if str(self.cfg.algorithm.name).lower() != "dqn":
                return 0.0
            frac = min(1.0, self.global_step / float(self.cfg.algorithm.epsilon_decay_steps))
            return float(self.cfg.algorithm.epsilon_start + frac * (self.cfg.algorithm.epsilon_end - self.cfg.algorithm.epsilon_start))

        def _maybe_eval_and_checkpoint(self) -> None:
            if self.global_step % int(self.cfg.trainer.eval_interval) == 0:
                from prl.evaluators.evaluator import Evaluator

                self.logger.log_metrics(Evaluator(self.eval_env, self.algorithm).evaluate(episodes=5), self.global_step)
            if self.global_step % int(self.cfg.trainer.checkpoint_interval) == 0:
                self.save(Path(self.cfg.output_dir) / "checkpoints" / f"step_{self.global_step}.pt")

        def save(self, path: str | Path) -> None:
            save_checkpoint(path, {"global_step": self.global_step, "algorithm": self.algorithm.state_dict(), "cfg": self.cfg})

        def resume(self, path: str | Path) -> None:
            payload = load_checkpoint(path, self.device)
            self.global_step = int(payload["global_step"])
            self.algorithm.load_state_dict(payload["algorithm"])
    ''')

    write("prl/evaluators/evaluator.py", r'''
    from __future__ import annotations

    from pathlib import Path
    from typing import Any

    import numpy as np


    class Evaluator:
        def __init__(self, env: Any, algorithm: Any, video_dir: str | Path | None = None):
            self.env = env
            self.algorithm = algorithm
            self.video_dir = Path(video_dir) if video_dir else None

        def evaluate(self, episodes: int = 10) -> dict[str, float]:
            rewards: list[float] = []
            lengths: list[int] = []
            successes = 0
            for _ in range(episodes):
                obs, _ = self.env.reset()
                done = False
                ep_reward = 0.0
                ep_len = 0
                last_info: dict[str, Any] = {}
                while not done:
                    action = self.algorithm.act(np.asarray(obs, dtype=np.float32).reshape(-1), deterministic=True)
                    if isinstance(action, tuple):
                        action = action[0]
                    obs, reward, terminated, truncated, last_info = self.env.step(action)
                    done = terminated or truncated
                    ep_reward += reward
                    ep_len += 1
                rewards.append(ep_reward)
                lengths.append(ep_len)
                successes += int(bool(last_info.get("success", ep_reward > 0)))
            return {
                "eval/avg_reward": float(np.mean(rewards)),
                "eval/success_rate": float(successes / max(1, episodes)),
                "eval/episode_length": float(np.mean(lengths)),
            }
    ''')

    write("prl/trainers/distributed.py", r'''
    from __future__ import annotations

    from dataclasses import dataclass
    from typing import Any


    @dataclass(slots=True)
    class ActorLearnerConfig:
        num_actors: int = 8
        rollout_fragment_length: int = 128
        learner_queue_size: int = 64


    class IMPALAActorLearner:
        """IMPALA-style extension point.

        Actors collect trajectories asynchronously, the learner consumes batches and applies
        V-trace style corrections. The class is intentionally backend-neutral; `ray_run`
        wires this contract to Ray actors.
        """

        def __init__(self, cfg: ActorLearnerConfig):
            self.cfg = cfg

        def start(self) -> None:
            raise NotImplementedError("connect to Ray, torch multiprocessing, or a custom actor pool")


    def ray_run(cfg: Any) -> None:
        import ray

        if not ray.is_initialized():
            ray.init()
        raise NotImplementedError("Ray actor pool integration point for large-scale rollouts")
    ''')

    write("prl/offline/algorithms.py", r'''
    from __future__ import annotations

    from abc import ABC, abstractmethod
    from typing import Any


    class OfflineAlgorithm(ABC):
        @abstractmethod
        def update_from_dataset(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError


    class BehaviorCloning(OfflineAlgorithm):
        def update_from_dataset(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError("BC trainer plugs supervised policy loss into this interface")


    class ConservativeQLearning(OfflineAlgorithm):
        def update_from_dataset(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError("CQL adds conservative Q regularization over dataset actions")


    class ImplicitQLearning(OfflineAlgorithm):
        def update_from_dataset(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError("IQL uses expectile value regression and advantage-weighted BC")


    class TD3BC(OfflineAlgorithm):
        def update_from_dataset(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError("TD3+BC combines deterministic actor-critic with BC regularization")
    ''')

    write("prl/multi_agent/interfaces.py", r'''
    from __future__ import annotations

    from abc import ABC, abstractmethod
    from typing import Any


    class MultiAgentAlgorithm(ABC):
        @abstractmethod
        def act(self, observations: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError

        @abstractmethod
        def update(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError


    class MAPPO(MultiAgentAlgorithm):
        def act(self, observations: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError

        def update(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError


    class QMIX(MultiAgentAlgorithm):
        def act(self, observations: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError

        def update(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError


    class MADDPG(MultiAgentAlgorithm):
        def act(self, observations: dict[str, Any]) -> dict[str, Any]:
            raise NotImplementedError

        def update(self, batch: Any) -> dict[str, float]:
            raise NotImplementedError
    ''')

    write("scripts/train.py", r'''
    from __future__ import annotations

    import hydra
    from omegaconf import DictConfig, OmegaConf

    from prl.trainers.trainer import Trainer


    @hydra.main(version_base=None, config_path="../configs", config_name="config")
    def main(cfg: DictConfig) -> None:
        print(OmegaConf.to_yaml(cfg))
        Trainer(cfg).train()


    if __name__ == "__main__":
        main()
    ''')

    write("scripts/evaluate.py", r'''
    from __future__ import annotations

    import argparse

    from omegaconf import OmegaConf

    from prl.evaluators.evaluator import Evaluator
    from prl.trainers.trainer import Trainer


    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/config.yaml")
        parser.add_argument("--checkpoint", required=True)
        args = parser.parse_args()
        cfg = OmegaConf.load(args.config)
        trainer = Trainer(cfg)
        trainer.resume(args.checkpoint)
        print(Evaluator(trainer.eval_env, trainer.algorithm).evaluate())


    if __name__ == "__main__":
        main()
    ''')

    write("scripts/export.py", r'''
    from __future__ import annotations

    import argparse
    from pathlib import Path

    import torch
    from omegaconf import OmegaConf

    from prl.trainers.trainer import Trainer


    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", default="configs/config.yaml")
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--output", default="policy.onnx")
        args = parser.parse_args()
        cfg = OmegaConf.load(args.config)
        trainer = Trainer(cfg)
        trainer.resume(args.checkpoint)
        obs_dim = trainer._obs_dim()
        dummy = torch.zeros(1, obs_dim, device=trainer.device)
        model = getattr(trainer.algorithm, "net", getattr(trainer.algorithm, "actor", None))
        if model is None:
            raise RuntimeError("algorithm has no exportable policy module")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(model, dummy, args.output, input_names=["obs"], output_names=["action_or_logits"], opset_version=17)


    if __name__ == "__main__":
        main()
    ''')

    write("tests/test_sum_tree.py", r'''
    from prl.buffers.sum_tree import SumTree


    def test_sum_tree_prefix_lookup() -> None:
        tree = SumTree(4)
        for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
            tree.update(i, p)
        assert tree.total == 10.0
        assert tree.find_prefixsum_idx(0.5) == 0
        assert tree.find_prefixsum_idx(3.5) == 2
    ''')

    write("tests/test_replay.py", r'''
    import numpy as np

    from prl.buffers.replay import NStepReplayBuffer, PrioritizedReplayBuffer, ReplayBuffer


    def test_replay_save_load(tmp_path) -> None:
        rb = ReplayBuffer((3,), tuple(), 8)
        for i in range(5):
            rb.add(np.ones(3) * i, i % 2, 1.0, np.ones(3) * (i + 1), False)
        batch = rb.sample(4)
        assert batch.obs.shape == (4, 3)
        path = tmp_path / "rb.npz"
        rb.save(path)
        other = ReplayBuffer((3,), tuple(), 8)
        other.load(path)
        assert len(other) == 5


    def test_prioritized_and_nstep() -> None:
        per = PrioritizedReplayBuffer((2,), tuple(), 16)
        nstep = NStepReplayBuffer(per, n_step=3, gamma=0.9)
        for i in range(5):
            nstep.add(np.ones(2) * i, 0, 1.0, np.ones(2) * (i + 1), False)
        batch = nstep.sample(2)
        assert batch.weights is not None
        per.update_priorities(batch.indices, np.ones(2))
    ''')

    write("tests/test_networks.py", r'''
    import torch

    from prl.networks.encoders import CNNEncoder, MLP, RecurrentEncoder, ResNetEncoder, TransformerEncoder
    from prl.networks.heads import ActorCritic, QNetwork


    def test_network_shapes() -> None:
        assert MLP(4, 2, [8])(torch.zeros(3, 4)).shape == (3, 2)
        assert QNetwork(4, 3, [16, 16], dueling=True)(torch.zeros(5, 4)).shape == (5, 3)
        ac = ActorCritic(4, 2, [16], continuous=False)
        assert ac.value(torch.zeros(5, 4)).shape == (5,)
        assert CNNEncoder(3, 32)(torch.zeros(2, 3, 64, 64)).shape == (2, 32)
        assert ResNetEncoder(3, 32)(torch.zeros(2, 3, 32, 32)).shape == (2, 32)
        assert TransformerEncoder(6, 16)(torch.zeros(2, 4, 6)).shape == (2, 16)
        assert RecurrentEncoder(6, 16, "gru")(torch.zeros(2, 4, 6)).shape == (2, 16)
    ''')

    write("tests/test_algorithms.py", r'''
    import numpy as np
    import torch
    from omegaconf import OmegaConf

    from prl.algorithms.dqn import DQN
    from prl.algorithms.ppo import PPO
    from prl.utils.types import Batch


    def test_dqn_update() -> None:
        cfg = OmegaConf.create({"network": {"hidden_sizes": [16, 16]}, "learning_rate": 1e-3, "gamma": 0.99, "dueling": True, "double_dqn": True, "max_grad_norm": 10.0})
        algo = DQN(4, 2, cfg, torch.device("cpu"))
        batch = Batch(np.zeros((8, 4), dtype=np.float32), np.zeros(8), np.ones(8), np.zeros((8, 4), dtype=np.float32), np.zeros(8))
        stats = algo.update(batch)
        assert "loss/q" in stats


    def test_ppo_action() -> None:
        cfg = OmegaConf.create({"network": {"hidden_sizes": [16]}, "learning_rate": 1e-3, "clip_coef": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "update_epochs": 1, "minibatch_size": 4, "max_grad_norm": 0.5})
        algo = PPO(4, 2, False, cfg, torch.device("cpu"))
        action, logp, value, entropy = algo.act(np.zeros(4, dtype=np.float32))
        assert action in [0, 1]
        assert isinstance(logp, float)
        assert isinstance(value, float)
        assert isinstance(entropy, float)
    ''')

    write("Dockerfile", r'''
    FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

    ENV PYTHONDONTWRITEBYTECODE=1 \
        PYTHONUNBUFFERED=1 \
        PIP_NO_CACHE_DIR=1

    RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip git ffmpeg libgl1 \
        && rm -rf /var/lib/apt/lists/*

    WORKDIR /workspace
    COPY pyproject.toml requirements.txt ./
    RUN python3.12 -m pip install --upgrade pip && python3.12 -m pip install -r requirements.txt
    COPY . .
    RUN python3.12 -m pip install -e .

    CMD ["python3.12", "scripts/train.py", "algorithm=ppo", "environment=cartpole"]
    ''')

    write("docker-compose.yml", r'''
    services:
      trainer:
        build: .
        shm_size: "8gb"
        volumes:
          - .:/workspace
          - ./outputs:/workspace/outputs
        environment:
          WANDB_MODE: offline
        deploy:
          resources:
            reservations:
              devices:
                - capabilities: [gpu]
        command: python3.12 scripts/train.py algorithm=ppo environment=cartpole trainer.total_timesteps=100000
      mlflow:
        image: ghcr.io/mlflow/mlflow:v2.14.1
        ports:
          - "5000:5000"
        command: mlflow server --host 0.0.0.0 --backend-store-uri sqlite:///mlflow.db --default-artifact-root /mlruns
    ''')

    write(".github/workflows/ci.yml", r'''
    name: CI

    on:
      push:
      pull_request:

    jobs:
      test:
        runs-on: ubuntu-latest
        steps:
          - uses: actions/checkout@v4
          - uses: actions/setup-python@v5
            with:
              python-version: "3.12"
          - name: Install
            run: |
              python -m pip install --upgrade pip
              pip install -e ".[dev]"
          - name: Ruff
            run: ruff check .
          - name: Mypy
            run: mypy prl
          - name: Pytest
            run: pytest
    ''')

    write("ARCHITECTURE.md", r'''
    # Production RL Framework Architecture

    Step 1: Project Design

    This framework separates environment IO, storage, neural networks, algorithm losses,
    training orchestration, evaluation, experiment tracking, distributed execution, offline RL,
    and multi-agent extensions.

    Step 2: Directory Structure

    ```text
    production_rl_framework/
      configs/
      prl/
        algorithms/
        buffers/
        environments/
        evaluators/
        experiment/
        multi_agent/
        networks/
        offline/
        trainers/
        utils/
      scripts/
      tests/
      Dockerfile
      docker-compose.yml
      .github/workflows/ci.yml
    ```

    Step 3: Module Responsibilities

    - `environments`: BaseEnv plus Gymnasium, PettingZoo, IsaacGym, CARLA adapters.
    - `buffers`: standard replay, prioritized replay with SumTree, N-step wrapper.
    - `networks`: MLP/CNN/ResNet/Transformer/LSTM/GRU encoders and policy/value/Q heads.
    - `algorithms`: DQN, PPO, SAC, TD3 update logic.
    - `trainers`: single GPU, DDP hook points, checkpoint resume, actor-learner extension.
    - `evaluators`: average reward, success rate, episode length, video extension point.
    - `experiment`: TensorBoard, W&B, MLflow.
    - `offline`: BC/CQL/IQL/TD3+BC interfaces.
    - `multi_agent`: MAPPO/QMIX/MADDPG interfaces.

    Step 4: ASCII Architecture Diagram

    ```text
    +----------------------+
    |   Environment Pool   |
    | Gym/PettingZoo/CARLA |
    +----------+-----------+
               |
               v
    +----------------------+
    |   Rollout Workers    |
    | Single/DDP/Ray Actor |
    +----------+-----------+
               |
               v
    +----------------------+
    | Replay Buffer System |
    | Replay / PER / Nstep |
    +----------+-----------+
               |
               v
    +----------------------+
    | RL Algorithm Engine  |
    | DQN/PPO/SAC/TD3/... |
    +----------+-----------+
               |
               v
    +----------------------+
    |   Neural Networks    |
    | MLP/CNN/ResNet/RNNs  |
    +----------+-----------+
               |
               v
    +----------------------+
    | Evaluation Service   |
    +----------+-----------+
               |
               v
    +----------------------+
    | Logging & Tracking   |
    | TB / W&B / MLflow    |
    +----------------------+
    ```

    Step 5: Core Class Design

    ```text
    BaseEnv
      + reset(seed) -> (obs, info)
      + step(action) -> (obs, reward, terminated, truncated, info)
        ^ GymnasiumAdapter / PettingZooAdapter / IsaacGymAdapter / CarlaAdapter

    Algorithm
      + act(obs, deterministic)
      + update(batch)
      + state_dict()
      + load_state_dict()
        ^ DQN / PPO / SAC / TD3

    ReplayBuffer
      + add()
      + sample()
      + save()
      + load()
        ^ PrioritizedReplayBuffer
        o NStepReplayBuffer

    Trainer
      + train()
      + save()
      + resume()
      o ExperimentLogger
      o Evaluator
    ```

    Step 6-10 are implemented in source, tests, Docker, CI, and README.
    ''')

    write("README.md", r'''
    # Production RL Framework

    A production-grade Python 3.12+ reinforcement learning framework with PyTorch 2.x,
    Gymnasium-compatible environments, Hydra/OmegaConf configuration, TensorBoard, W&B,
    MLflow, checkpoint resume, Docker, CI, and extension points for distributed RL,
    offline RL, and multi-agent RL.

    ## Train

    ```bash
    pip install -e ".[dev]"
    python scripts/train.py algorithm=ppo environment=cartpole trainer.total_timesteps=100000
    python scripts/train.py algorithm=dqn environment=cartpole
    ```

    ## Evaluate

    ```bash
    python scripts/evaluate.py --config configs/config.yaml --checkpoint outputs/.../checkpoints/step_100000.pt
    ```

    ## Resume

    ```bash
    python scripts/train.py trainer.resume_from=outputs/.../checkpoints/step_100000.pt
    ```

    ## Export

    ```bash
    python scripts/export.py --checkpoint outputs/.../checkpoints/step_100000.pt --output exports/policy.onnx
    ```

    ## Deploy

    ```bash
    docker compose up --build trainer
    ```

    ## Quality Gates

    ```bash
    ruff check .
    mypy prl
    pytest
    ```

    ## Supported Capabilities

    - Algorithms implemented: DQN with Double/Dueling/PER/N-step support, PPO with GAE and clipped objective, SAC with automatic entropy tuning, TD3 with delayed update and target smoothing.
    - Networks: MLP, CNN, ResNet encoder, Transformer encoder, LSTM/GRU encoder, actor, critic, value, Q heads.
    - Environment layer: BaseEnv adapters for Gymnasium/OpenAI Gym style, PettingZoo, IsaacGym, CARLA.
    - Training: single GPU, DDP hook, mixed precision-ready config, checkpoint resume.
    - Distributed RL: IMPALA-style actor-learner contract and Ray extension point.
    - Offline RL extension interfaces: BC, CQL, IQL, TD3+BC.
    - Multi-agent extension interfaces: MAPPO, QMIX, MADDPG.

    ## Notes

    This repository is intentionally framework-grade: adding a new algorithm requires adding
    a class under `prl/algorithms`, registering it with `register_algorithm`, and adding a
    Hydra config under `configs/algorithm`, without rewriting the trainer or environment
    interfaces.
    ''')


if __name__ == "__main__":
    main()
