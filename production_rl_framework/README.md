# Production RL Framework

A production-grade Python 3.12+ reinforcement learning framework with PyTorch 2.x,
Gymnasium-compatible environments, Hydra/OmegaConf configuration, TensorBoard, W&B,
MLflow, checkpoint resume, Docker, CI, and extension points for distributed RL,
offline RL, and multi-agent RL.

## Train

```bash
pip install -e ".[dev]"
python scripts/train.py algorithm=ppo environment=cartpole trainer.total_timesteps=100000
python scripts/train.py algorithm=dqn environment=cartpole
```

## Evaluate

```bash
python scripts/evaluate.py --config configs/config.yaml --checkpoint outputs/.../checkpoints/step_100000.pt
```

## Resume

```bash
python scripts/train.py trainer.resume_from=outputs/.../checkpoints/step_100000.pt
```

## Export

```bash
python scripts/export.py --checkpoint outputs/.../checkpoints/step_100000.pt --output exports/policy.onnx
```

## Deploy

```bash
docker compose up --build trainer
```

## Quality Gates

```bash
ruff check .
mypy prl
pytest
```

## Supported Capabilities

- Algorithms implemented: DQN with Double/Dueling/PER/N-step support, PPO with GAE and clipped objective, SAC with automatic entropy tuning, TD3 with delayed update and target smoothing.
- Networks: MLP, CNN, ResNet encoder, Transformer encoder, LSTM/GRU encoder, actor, critic, value, Q heads.
- Environment layer: BaseEnv adapters for Gymnasium/OpenAI Gym style, PettingZoo, IsaacGym, CARLA.
- Training: single GPU, DDP hook, mixed precision-ready config, checkpoint resume.
- Distributed RL: IMPALA-style actor-learner contract and Ray extension point.
- Offline RL extension interfaces: BC, CQL, IQL, TD3+BC.
- Multi-agent extension interfaces: MAPPO, QMIX, MADDPG.

## Notes

This repository is intentionally framework-grade: adding a new algorithm requires adding
a class under `prl/algorithms`, registering it with `register_algorithm`, and adding a
Hydra config under `configs/algorithm`, without rewriting the trainer or environment
interfaces.
