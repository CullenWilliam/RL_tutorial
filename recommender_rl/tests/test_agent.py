"""Simple English notes for `recommender_rl/tests/test_agent.py`."""
import importlib.util
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import RecommenderEnv


def test_agent_action_when_torch_available():
    if importlib.util.find_spec("torch") is None:
        return
    env = RecommenderEnv(seed=7)
    obs, _ = env.reset()
    from agents.dqn_agent import DQNAgent
    agent = DQNAgent(env.observation_space.shape[0], 8, {"device": "cpu"})
    action = agent.act(obs, epsilon=0.0)
    env.step(action)
