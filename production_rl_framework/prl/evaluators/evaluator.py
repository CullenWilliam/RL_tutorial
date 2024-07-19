from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/evaluators/evaluator.py`."""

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
