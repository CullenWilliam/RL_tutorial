"""Simple English notes for `autonomous_driving_decision/trainers/trainer.py`."""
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
