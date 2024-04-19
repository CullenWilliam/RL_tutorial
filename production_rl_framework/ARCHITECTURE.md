# Production RL Framework Architecture

Step 1: Project Design

This framework separates environment IO, storage, neural networks, algorithm losses,
training orchestration, evaluation, experiment tracking, distributed execution, offline RL,
and multi-agent extensions.

Step 2: Directory Structure

```text
production_rl_framework/
  configs/
  prl/
    algorithms/
    buffers/
    environments/
    evaluators/
    experiment/
    multi_agent/
    networks/
    offline/
    trainers/
    utils/
  scripts/
  tests/
  Dockerfile
  docker-compose.yml
  .github/workflows/ci.yml
```

Step 3: Module Responsibilities

- `environments`: BaseEnv plus Gymnasium, PettingZoo, IsaacGym, CARLA adapters.
- `buffers`: standard replay, prioritized replay with SumTree, N-step wrapper.
- `networks`: MLP/CNN/ResNet/Transformer/LSTM/GRU encoders and policy/value/Q heads.
- `algorithms`: DQN, PPO, SAC, TD3 update logic.
- `trainers`: single GPU, DDP hook points, checkpoint resume, actor-learner extension.
- `evaluators`: average reward, success rate, episode length, video extension point.
- `experiment`: TensorBoard, W&B, MLflow.
- `offline`: BC/CQL/IQL/TD3+BC interfaces.
- `multi_agent`: MAPPO/QMIX/MADDPG interfaces.

Step 4: ASCII Architecture Diagram

```text
+----------------------+
|   Environment Pool   |
| Gym/PettingZoo/CARLA |
+----------+-----------+
           |
           v
+----------------------+
|   Rollout Workers    |
| Single/DDP/Ray Actor |
+----------+-----------+
           |
           v
+----------------------+
| Replay Buffer System |
| Replay / PER / Nstep |
+----------+-----------+
           |
           v
+----------------------+
| RL Algorithm Engine  |
| DQN/PPO/SAC/TD3/... |
+----------+-----------+
           |
           v
+----------------------+
|   Neural Networks    |
| MLP/CNN/ResNet/RNNs  |
+----------+-----------+
           |
           v
+----------------------+
| Evaluation Service   |
+----------+-----------+
           |
           v
+----------------------+
| Logging & Tracking   |
| TB / W&B / MLflow    |
+----------------------+
```

Step 5: Core Class Design

```text
BaseEnv
  + reset(seed) -> (obs, info)
  + step(action) -> (obs, reward, terminated, truncated, info)
    ^ GymnasiumAdapter / PettingZooAdapter / IsaacGymAdapter / CarlaAdapter

Algorithm
  + act(obs, deterministic)
  + update(batch)
  + state_dict()
  + load_state_dict()
    ^ DQN / PPO / SAC / TD3

ReplayBuffer
  + add()
  + sample()
  + save()
  + load()
    ^ PrioritizedReplayBuffer
    o NStepReplayBuffer

Trainer
  + train()
  + save()
  + resume()
  o ExperimentLogger
  o Evaluator
```

Step 6-10 are implemented in source, tests, Docker, CI, and README.
