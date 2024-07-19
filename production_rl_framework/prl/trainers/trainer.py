from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/trainers/trainer.py`."""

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
