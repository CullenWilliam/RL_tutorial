from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/environments/base.py`."""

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
