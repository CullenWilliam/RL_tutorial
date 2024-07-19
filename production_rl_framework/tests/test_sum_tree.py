"""Simple English notes for `production_rl_framework/tests/test_sum_tree.py`."""
from prl.buffers.sum_tree import SumTree


def test_sum_tree_prefix_lookup() -> None:
    tree = SumTree(4)
    for i, p in enumerate([1.0, 2.0, 3.0, 4.0]):
        tree.update(i, p)
    assert tree.total == 10.0
    assert tree.find_prefixsum_idx(0.5) == 0
    assert tree.find_prefixsum_idx(3.5) == 2
