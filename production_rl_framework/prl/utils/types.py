from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/utils/types.py`."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float32]


@dataclass(slots=True)
class Transition:
    obs: Array
    action: npt.NDArray[Any] | int | float
    reward: float
    next_obs: Array
    terminated: bool
    truncated: bool
    info: dict[str, Any]

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(slots=True)
class Batch:
    obs: Any
    actions: Any
    rewards: Any
    next_obs: Any
    dones: Any
    weights: Any | None = None
    indices: Any | None = None
