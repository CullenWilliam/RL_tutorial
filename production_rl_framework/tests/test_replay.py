"""Simple English notes for `production_rl_framework/tests/test_replay.py`."""
import numpy as np

from prl.buffers.replay import NStepReplayBuffer, PrioritizedReplayBuffer, ReplayBuffer


def test_replay_save_load(tmp_path) -> None:
    rb = ReplayBuffer((3,), tuple(), 8)
    for i in range(5):
        rb.add(np.ones(3) * i, i % 2, 1.0, np.ones(3) * (i + 1), False)
    batch = rb.sample(4)
    assert batch.obs.shape == (4, 3)
    path = tmp_path / "rb.npz"
    rb.save(path)
    other = ReplayBuffer((3,), tuple(), 8)
    other.load(path)
    assert len(other) == 5


def test_prioritized_and_nstep() -> None:
    per = PrioritizedReplayBuffer((2,), tuple(), 16)
    nstep = NStepReplayBuffer(per, n_step=3, gamma=0.9)
    for i in range(5):
        nstep.add(np.ones(2) * i, 0, 1.0, np.ones(2) * (i + 1), False)
    batch = nstep.sample(2)
    assert batch.weights is not None
    per.update_priorities(batch.indices, np.ones(2))
