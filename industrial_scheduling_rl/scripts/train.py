"""Simple English notes for `industrial_scheduling_rl/scripts/train.py`."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import IndustrialSchedulingEnv
from agents.dqn_agent import DQNAgent
from trainers.trainer import DQNTrainer
from utils.config import load_config
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    set_seed(int(cfg.get("seed", 42)))
    env = IndustrialSchedulingEnv(max_steps=int(cfg["env"].get("max_steps", 100)), seed=int(cfg.get("seed", 42)))
    agent = DQNAgent(env.observation_space.shape[0], 6, cfg['agent'] | {'device': cfg.get('device', 'cpu')})
    trainer = DQNTrainer(env, agent, cfg)
    ckpt = trainer.train(root / cfg.get("checkpoint", "checkpoints/latest.pt"))
    print(f"saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
