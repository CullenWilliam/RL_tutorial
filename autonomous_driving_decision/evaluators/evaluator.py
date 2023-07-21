"""Simple English notes for `autonomous_driving_decision/evaluators/evaluator.py`."""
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
