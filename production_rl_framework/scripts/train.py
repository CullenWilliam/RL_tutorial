from __future__ import annotations

"""Simple English notes for `production_rl_framework/scripts/train.py`."""

import hydra
from omegaconf import DictConfig, OmegaConf

from prl.trainers.trainer import Trainer


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    Trainer(cfg).train()


if __name__ == "__main__":
    main()
