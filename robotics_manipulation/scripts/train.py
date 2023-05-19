"""Simple English notes for `robotics_manipulation/scripts/train.py`."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from envs.domain_env import RoboticsManipulationEnv
from agents.ppo_agent import PPOAgent
from trainers.trainer import PPOTrainer
from utils.config import load_config
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    set_seed(int(cfg.get("seed", 42)))
    env = RoboticsManipulationEnv(max_steps=int(cfg["env"].get("max_steps", 100)), seed=int(cfg.get("seed", 42)))
    agent = PPOAgent(env.observation_space.shape[0], 3, True, cfg['agent'] | {'device': cfg.get('device', 'cpu')})
    trainer = PPOTrainer(env, agent, cfg)
    ckpt = trainer.train(root / cfg.get("checkpoint", "checkpoints/latest.pt"))
    print(f"saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
