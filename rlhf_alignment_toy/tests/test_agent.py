"""Simple English notes for `rlhf_alignment_toy/tests/test_agent.py`."""
import importlib.util
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import RLHFAlignmentEnv


def test_agent_action_when_torch_available():
    if importlib.util.find_spec("torch") is None:
        return
    env = RLHFAlignmentEnv(seed=7)
    obs, _ = env.reset()
    from agents.ppo_agent import PPOAgent
    agent = PPOAgent(env.observation_space.shape[0], 6, False, {"device": "cpu"})
    action, _, _ = agent.act(obs)
    env.step(action)
