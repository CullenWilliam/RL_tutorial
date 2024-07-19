from __future__ import annotations

"""Simple English notes for `production_rl_framework/scripts/export.py`."""

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from prl.trainers.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="policy.onnx")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    trainer = Trainer(cfg)
    trainer.resume(args.checkpoint)
    obs_dim = trainer._obs_dim()
    dummy = torch.zeros(1, obs_dim, device=trainer.device)
    model = getattr(trainer.algorithm, "net", getattr(trainer.algorithm, "actor", None))
    if model is None:
        raise RuntimeError("algorithm has no exportable policy module")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy, args.output, input_names=["obs"], output_names=["action_or_logits"], opset_version=17)


if __name__ == "__main__":
    main()
