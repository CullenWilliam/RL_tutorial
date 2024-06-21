from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/registry.py`."""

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
