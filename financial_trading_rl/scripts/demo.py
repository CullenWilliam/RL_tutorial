"""Simple English notes for `financial_trading_rl/scripts/demo.py`."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import TradingEnv


def main():
    env = TradingEnv(seed=0)
    obs, _ = env.reset()
    total = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    print({"random_episode_reward": round(total, 3), "last_info": info})


if __name__ == "__main__":
    main()
