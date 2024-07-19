from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/experiment/logger.py`."""

from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    def __init__(self, run_dir: str | Path, cfg: Any):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(self.run_dir / "tensorboard") if cfg.logging.tensorboard else None
        self.wandb = None
        self.mlflow = None
        if cfg.logging.wandb.enabled:
            import wandb

            self.wandb = wandb.init(
                project=cfg.logging.wandb.project,
                entity=cfg.logging.wandb.entity,
                config=dict(cfg),
                dir=str(self.run_dir),
            )
        if cfg.logging.mlflow.enabled:
            import mlflow

            self.mlflow = mlflow
            if cfg.logging.mlflow.tracking_uri:
                mlflow.set_tracking_uri(cfg.logging.mlflow.tracking_uri)
            mlflow.set_experiment(cfg.logging.mlflow.experiment)
            mlflow.start_run(run_name=cfg.experiment_name)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if self.tb:
            for key, value in metrics.items():
                self.tb.add_scalar(key, value, step)
        if self.wandb:
            self.wandb.log(metrics | {"step": step})
        if self.mlflow:
            for key, value in metrics.items():
                self.mlflow.log_metric(key, value, step=step)

    def close(self) -> None:
        if self.tb:
            self.tb.close()
        if self.wandb:
            self.wandb.finish()
        if self.mlflow:
            self.mlflow.end_run()
