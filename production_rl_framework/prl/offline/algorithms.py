from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/offline/algorithms.py`."""

from abc import ABC, abstractmethod
from typing import Any


class OfflineAlgorithm(ABC):
    @abstractmethod
    def update_from_dataset(self, batch: Any) -> dict[str, float]:
        raise NotImplementedError


class BehaviorCloning(OfflineAlgorithm):
    def update_from_dataset(self, batch: Any) -> dict[str, float]:
        raise NotImplementedError("BC trainer plugs supervised policy loss into this interface")


class ConservativeQLearning(OfflineAlgorithm):
    def update_from_dataset(self, batch: Any) -> dict[str, float]:
        raise NotImplementedError("CQL adds conservative Q regularization over dataset actions")


class ImplicitQLearning(OfflineAlgorithm):
    def update_from_dataset(self, batch: Any) -> dict[str, float]:
        raise NotImplementedError("IQL uses expectile value regression and advantage-weighted BC")


class TD3BC(OfflineAlgorithm):
    def update_from_dataset(self, batch: Any) -> dict[str, float]:
        raise NotImplementedError("TD3+BC combines deterministic actor-critic with BC regularization")
