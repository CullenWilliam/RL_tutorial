from __future__ import annotations

"""Simple English notes for `production_rl_framework/scripts/evaluate.py`."""

import argparse

from omegaconf import OmegaConf

from prl.evaluators.evaluator import Evaluator
from prl.trainers.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    trainer = Trainer(cfg)
    trainer.resume(args.checkpoint)
    print(Evaluator(trainer.eval_env, trainer.algorithm).evaluate())


if __name__ == "__main__":
    main()
