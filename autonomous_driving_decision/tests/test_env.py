"""Simple English notes for `autonomous_driving_decision/tests/test_env.py`."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import DrivingDecisionEnv


def test_env_step():
    env = DrivingDecisionEnv(seed=123)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    next_obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert next_obs.shape == env.observation_space.shape
    assert isinstance(float(reward), float)
    assert isinstance(info, dict)
