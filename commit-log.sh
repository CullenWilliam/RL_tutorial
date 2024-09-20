# Industrial Reinforcement Learning Tutorial

This workspace contains six runnable reinforcement learning projects built from common industrial use cases. The style is intentionally tutorial-friendly: each project has its own environment, agent, model, buffer, trainer, evaluator, configuration, scripts, tests, background notes and synthetic data.

The English used in this repository follows a neutral Belgian and EU technical style: concise, formal, and using spellings such as behaviour, modelling and optimisation.

## 1. What You Will Learn

- How to turn an industrial problem into an MDP: state, action, reward, transition and termination.
- How to choose between PPO and DQN for on-policy and off-policy learning.
- How to organise a practical RL project with `envs/`, `agents/`, `models/`, `buffers/`, `trainers/` and `evaluators/`.
- How to run a random baseline, train a policy, save a checkpoint and run deterministic inference.
- How to use synthetic CSV/JSON data for interface development, offline pipelines and smoke tests.

## 2. Environment Setup

Recommended stack:

- Python 3.10+
- NumPy
- PyTorch
- YAML configuration
- Gymnasium-style custom environments
- CSV/JSON synthetic datasets

Install the tutorial dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch is not installed yet, you can still run the random demos because they only need NumPy:

```bash
python robotics_manipulation/scripts/demo.py
```

## 3. The Six Projects

| Project | Purpose | Algorithm | Main Stack | What You Learn |
|---|---|---|---|---|
| `robotics_manipulation` | Train a robot arm policy for reaching and grasping under noisy dynamics. | PPO | Continuous-control environment, Actor-Critic networks, rollout buffer, PyTorch trainer | continuous control, reward shaping, action smoothing, success-rate evaluation |
| `autonomous_driving_decision` | Learn a behaviour policy for keeping lane, braking, accelerating and lane changing. | PPO | Discrete-action driving environment, policy-gradient updates, safety penalties, PyTorch trainer | closed-loop decision making, comfort rewards, collision penalties, scenario evaluation |
| `recommender_rl` | Optimise long-term session engagement instead of one-step click probability. | DQN | User/item CSV data, discrete actions, replay buffer, Q-network, PyTorch trainer | off-policy learning, feedback loops, exploration budget, long-term reward design |
| `financial_trading_rl` | Train a policy for buy, hold and sell decisions with transaction costs. | PPO | Time-series features, synthetic OHLCV data, PnL rewards, risk penalties, PyTorch trainer | non-stationary data, transaction costs, drawdown risk, walk-forward thinking |
| `industrial_scheduling_rl` | Learn dispatching decisions for jobs, machines and constrained production resources. | DQN | Job-shop style CSV data, discrete scheduling actions, replay buffer, Q-network | resource allocation, constraint-aware rewards, utilisation metrics, dispatching baselines |
| `rlhf_alignment_toy` | Simulate preference optimisation with prompts, candidate responses and reward scores. | PPO | Prompt/response preference data, reward-model scores, PPO-style policy optimisation | preference learning, KL risk, reward hacking, alignment evaluation |

## 4. Suggested Learning Path

### Step 1: Read the background notes

```bash
doc/README.md
```

Examples:

```bash
doc/robotics_manipulation.md
doc/recommender_rl.md
doc/rlhf_alignment_toy.md
```

### Step 2: Inspect the data

```bash
data/README.md
data/manifest.json
```

Example recommender data:

```bash
data/recommender_rl/users.csv
data/recommender_rl/items.csv
data/recommender_rl/interactions.csv
```

### Step 3: Run random baselines

```bash
python robotics_manipulation/scripts/demo.py
python autonomous_driving_decision/scripts/demo.py
python recommender_rl/scripts/demo.py
python financial_trading_rl/scripts/demo.py
python industrial_scheduling_rl/scripts/demo.py
python rlhf_alignment_toy/scripts/demo.py
```

### Step 4: Train a model

```bash
cd robotics_manipulation
python scripts/train.py --config configs/default.yaml
```

The default checkpoint is written to:

```bash
checkpoints/latest.pt
```

### Step 5: Run inference

In this workspace, inference means deterministic evaluation of a saved policy:

```bash
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

## 5. Project Commands

### Robotics Manipulation

Purpose: Train a robot arm policy for reaching and grasping under noisy dynamics.

```bash
cd robotics_manipulation
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

### Autonomous Driving Decision

Purpose: Learn a behaviour policy for keeping lane, braking, accelerating and lane changing.

```bash
cd autonomous_driving_decision
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

### Recommender Systems RL

Purpose: Optimise long-term session engagement instead of one-step click probability.

```bash
cd recommender_rl
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

### Financial Trading RL

Purpose: Train a policy for buy, hold and sell decisions with transaction costs.

```bash
cd financial_trading_rl
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

### Industrial Scheduling RL

Purpose: Learn dispatching decisions for jobs, machines and constrained production resources.

```bash
cd industrial_scheduling_rl
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

### LLM Alignment / RLHF

Purpose: Simulate preference optimisation with prompts, candidate responses and reward scores.

```bash
cd rlhf_alignment_toy
python scripts/demo.py
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

## 6. Project Structure

Each tutorial project follows the same layout:

```text
project_name/
  configs/      Hyperparameters
  envs/         Custom environment
  agents/       PPO or DQN implementation
  models/       PyTorch networks
  buffers/      Rollout or replay buffer
  trainers/     Training loop
  evaluators/   Inference and evaluation
  utils/        Seeding, logging, normalisation and config helpers
  scripts/      demo.py, train.py and eval.py
  tests/        Unit tests
  README.md     Project-specific notes
```

## 7. Production Framework

For a broader production-grade RL framework, open:

```bash
production_rl_framework/
```

It includes Hydra, TensorBoard, W&B, MLflow, Docker, CI, DDP hooks, SAC, TD3, PER, N-step replay, offline RL interfaces and multi-agent RL interfaces.
