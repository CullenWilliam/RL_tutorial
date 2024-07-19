"""Simple English notes for `production_rl_framework/tests/test_algorithms.py`."""
import numpy as np
import torch
from omegaconf import OmegaConf

from prl.algorithms.dqn import DQN
from prl.algorithms.ppo import PPO
from prl.utils.types import Batch


def test_dqn_update() -> None:
    cfg = OmegaConf.create({"network": {"hidden_sizes": [16, 16]}, "learning_rate": 1e-3, "gamma": 0.99, "dueling": True, "double_dqn": True, "max_grad_norm": 10.0})
    algo = DQN(4, 2, cfg, torch.device("cpu"))
    batch = Batch(np.zeros((8, 4), dtype=np.float32), np.zeros(8), np.ones(8), np.zeros((8, 4), dtype=np.float32), np.zeros(8))
    stats = algo.update(batch)
    assert "loss/q" in stats


def test_ppo_action() -> None:
    cfg = OmegaConf.create({"network": {"hidden_sizes": [16]}, "learning_rate": 1e-3, "clip_coef": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "update_epochs": 1, "minibatch_size": 4, "max_grad_norm": 0.5})
    algo = PPO(4, 2, False, cfg, torch.device("cpu"))
    action, logp, value, entropy = algo.act(np.zeros(4, dtype=np.float32))
    assert action in [0, 1]
    assert isinstance(logp, float)
    assert isinstance(value, float)
    assert isinstance(entropy, float)
