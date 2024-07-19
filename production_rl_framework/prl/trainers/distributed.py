from __future__ import annotations

"""Simple English notes for `production_rl_framework/prl/trainers/distributed.py`."""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ActorLearnerConfig:
    num_actors: int = 8
    rollout_fragment_length: int = 128
    learner_queue_size: int = 64


class IMPALAActorLearner:
    """IMPALA-style extension point.

    Actors collect trajectories asynchronously, the learner consumes batches and applies
    V-trace style corrections. The class is intentionally backend-neutral; `ray_run`
    wires this contract to Ray actors.
    """

    def __init__(self, cfg: ActorLearnerConfig):
        self.cfg = cfg

    def start(self) -> None:
        raise NotImplementedError("connect to Ray, torch multiprocessing, or a custom actor pool")


def ray_run(cfg: Any) -> None:
    import ray

    if not ray.is_initialized():
        ray.init()
    raise NotImplementedError("Ray actor pool integration point for large-scale rollouts")
