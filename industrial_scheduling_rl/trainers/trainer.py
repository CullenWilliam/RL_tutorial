"""Simple English notes for `industrial_scheduling_rl/trainers/trainer.py`."""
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
