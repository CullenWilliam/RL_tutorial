from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/multi_agent/interfaces.py`."""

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
