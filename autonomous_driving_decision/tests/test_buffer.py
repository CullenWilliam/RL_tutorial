"""Simple English notes for `autonomous_driving_decision/tests/test_buffer.py`."""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from buffers.replay_buffer import ReplayBuffer


def test_replay_buffer_sample():
    rb = ReplayBuffer(obs_dim=3, capacity=10)
    for i in range(5):
        rb.add(np.ones(3) * i, 1, 0.5, np.ones(3) * (i + 1), False)
    batch = rb.sample(4)
    assert batch["obs"].shape == (4, 3)
    assert len(rb) == 5
