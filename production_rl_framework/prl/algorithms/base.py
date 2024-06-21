from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/algorithms/base.py`."""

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
