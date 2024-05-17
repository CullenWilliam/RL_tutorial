from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/environments/adapters.py`."""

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
