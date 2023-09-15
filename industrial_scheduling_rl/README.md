# Industrial Scheduling RL

=================================================
PROJECT: Industrial Scheduling RL
=================================================

[1] Algorithm Understanding

- Domain: job assignment and machine utilization optimization.
- State space: R^9 continuous feature vector from the simulator.
- Action space: 6 discrete actions.
- Reward design: task progress minus safety/cost penalties, with terminal success or risk terms where relevant.
- Policy/value structure: MLP policy plus value function for PPO, or MLP Q-network for DQN.
- Learning style: off-policy, model-free, online interaction.

[2] Mathematical Formulation

MDP: M = (S, A, P, R, gamma), where S is the observation vector, A is the domain action set,
P is the simulator transition, R is the shaped industrial objective, and gamma is configured in `configs/default.yaml`.

Bellman equation:

`Q*(s,a)=E[R(s,a)+gamma max_a' Q*(s',a')]`

Policy/update rule:

`theta <- theta - alpha grad_theta L_DQN; periodically copy theta to target`

Loss:

`L = Huber(Q(s,a) - (r + gamma(1-d)max_a'Q_target(s',a')))`

[3] System Architecture

```text
industrial_scheduling_rl/
  configs/      hyperparameters
  envs/         custom Gymnasium-style environment
  agents/       PPO or DQN update logic
  models/       PyTorch MLP networks
  buffers/      rollout or replay storage
  trainers/     step loop, sampling, optimization, checkpointing
  evaluators/   deterministic evaluation
  utils/        seed, logging, normalization, config loading
  scripts/      train.py, eval.py, demo.py
  tests/        env, buffer, agent sanity tests
  main.py       CLI entry point
```

Data flow: environment observation -> normalization -> agent inference -> action -> environment reward/next state -> buffer -> gradient update -> metrics/checkpoint.

Training flow: reset env, collect transitions, compute returns or sample replay batch, update neural network with gradient clipping, log reward/loss, save checkpoint, evaluate deterministic policy.

[4] Full Implementation

The full runnable code is in this directory. Core implementation files:

- `envs/domain_env.py`
- `agents/dqn_agent.py`
- `models/mlp.py`
- `trainers/trainer.py`

[5] Training Script

```bash
python scripts/train.py --config configs/default.yaml
```

[6] Evaluation Script

```bash
python scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt
```

[7] Experiments

- Baseline: random policy from `scripts/demo.py`.
- Improved: trained DQN with replay buffer and target network policy.
- Ablations: remove observation normalization, remove reward shaping, disable gradient clipping, change network width, change gamma.
- Expected reward curve: noisy early exploration, then monotonic trend improvement with temporary drops after policy updates.
- Failure modes: reward hacking, distribution shift, unstable value estimates, insufficient exploration.

[8] Notes (production issues)

- Replace toy env with MuJoCo/CARLA/online logs only behind the `envs/` interface.
- Keep action safety shields outside the learned policy for safety-critical deployment.
- Track throughput, latency, utilization rate and not only episode reward.
- Use deterministic seeds for regression tests and randomized seeds for robustness tests.
