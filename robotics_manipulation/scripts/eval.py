"""Simple English notes for `robotics_manipulation/scripts/eval.py`."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import RoboticsManipulationEnv
from agents.ppo_agent import PPOAgent
from evaluators.evaluator import Evaluator
from utils.config import load_config
from utils.normalization import RunningMeanStd
from utils.seed import set_seed
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    set_seed(int(cfg.get("seed", 42)))
    env = RoboticsManipulationEnv(max_steps=int(cfg["env"].get("max_steps", 100)), seed=int(cfg.get("seed", 42)))
    agent = PPOAgent(env.observation_space.shape[0], 3, True, cfg['agent'] | {'device': cfg.get('device', 'cpu')})
    ckpt = Path(args.checkpoint) if args.checkpoint else root / cfg.get("checkpoint", "checkpoints/latest.pt")
    agent.load(ckpt)
    obs_rms = None
    norm_path = Path(str(ckpt) + ".obs_rms.npz")
    if norm_path.exists():
        payload = np.load(norm_path)
        obs_rms = RunningMeanStd(env.observation_space.shape)
        obs_rms.mean = payload["mean"]
        obs_rms.var = payload["var"]
        obs_rms.count = float(payload["count"])
    result = Evaluator(env, agent, obs_rms=obs_rms).run(int(cfg["evaluation"].get("episodes", 5)))
    print(result)


if __name__ == "__main__":
    main()
