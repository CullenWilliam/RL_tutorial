"""Simple English notes for `robotics_manipulation/tests/test_agent.py`."""
import importlib.util
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import RoboticsManipulationEnv


def test_agent_action_when_torch_available():
    if importlib.util.find_spec("torch") is None:
        return
    env = RoboticsManipulationEnv(seed=7)
    obs, _ = env.reset()
    from agents.ppo_agent import PPOAgent
    agent = PPOAgent(env.observation_space.shape[0], 3, True, {"device": "cpu"})
    action, _, _ = agent.act(obs)
    env.step(action)
