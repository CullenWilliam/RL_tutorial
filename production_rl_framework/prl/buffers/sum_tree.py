from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/buffers/sum_tree.py`."""

import numpy as np


class SumTree:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[0])

    def update(self, index: int, priority: float) -> None:
        tree_index = index + self.capacity - 1
        delta = priority - self.tree[tree_index]
        self.tree[tree_index] = priority
        while tree_index != 0:
            tree_index = (tree_index - 1) // 2
            self.tree[tree_index] += delta

    def find_prefixsum_idx(self, mass: float) -> int:
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            if mass <= self.tree[left]:
                idx = left
            else:
                mass -= self.tree[left]
                idx = left + 1
        return idx - self.capacity + 1
