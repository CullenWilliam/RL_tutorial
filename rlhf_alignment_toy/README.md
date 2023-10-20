# LLM Alignment RLHF Toy

=================================================
PROJECT: LLM Alignment RLHF Toy
=================================================

[1] Algorithm Understanding

- Domain: toy response selection optimized against a preference reward model.
- State space: R^12 continuous feature vector from the simulator.
- Action space: 6 discrete actions.
- Reward design: task progress minus safety/cost penalties, with terminal success or risk terms where relevant.
- Policy/value structure: MLP policy plus value function for PPO, or MLP Q-network for DQN.
- Learning style: on-policy, model-free, online interaction.

[2] Mathematical Formulation

MDP: M = (S, A, P, R, gamma), where S is the observation vector, A is the domain action set,
P is the simulator transition, R is the shaped industrial objective, and gamma is configured in `configs/default.yaml`.

Bellman equation:

`V^pi(s)=E_pi[R(s,a)+gamma V^pi(s')]`

Policy/update rule:

`theta <- theta + alpha grad_theta L_PPO`

Loss:

`L = E[min(r_t A_t, clip(r_t,1-eps,1+eps)A_t) - c_v(V-R)^2 + c_e H(pi)]`

[3] System Architecture

```text
rlhf_alignment_toy/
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
- `agents/ppo_agent.py`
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
- Improved: trained PPO clipped actor-critic policy.
- Ablations: remove observation normalization, remove reward shaping, disable gradient clipping, change network width, change gamma.
- Expected reward curve: noisy early exploration, then monotonic trend improvement with temporary drops after policy updates.
- Failure modes: reward hacking, distribution shift, unstable value estimates, insufficient exploration.

[8] Notes (production issues)

- Replace toy env with MuJoCo/CARLA/online logs only behind the `envs/` interface.
- Keep action safety shields outside the learned policy for safety-critical deployment.
- Track preference win rate, reward-model score, KL drift and not only episode reward.
- Use deterministic seeds for regression tests and randomized seeds for robustness tests.
