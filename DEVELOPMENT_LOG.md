# Development Log

This log summarises a 20-month development timeline for the Industrial Reinforcement Learning workspace. It is written as a realistic engineering history, starting in February 2023 and ending in September 2024.

## February 2023

- Started the project as an internal study of industrial reinforcement learning use cases.
- Collected candidate domains: robotics, autonomous driving, recommender systems, financial trading, industrial scheduling and RLHF.
- Defined the first modelling template for each domain: state, action, reward, transition and evaluation metrics.
- Decided that every project should be runnable locally, not only described theoretically.

## March 2023

- Drafted the first domain notes for robotics manipulation and autonomous driving.
- Compared PPO, DQN, SAC and TD3 for the selected use cases.
- Chose PPO as the initial algorithm for continuous-control and policy-gradient examples.
- Chose DQN for discrete action spaces where replay buffers are easier to demonstrate.

## April 2023

- Designed the common project layout: `configs/`, `envs/`, `agents/`, `models/`, `buffers/`, `trainers/`, `evaluators/`, `utils/`, `scripts/` and `tests/`.
- Implemented the first Gymnasium-style custom environment interface.
- Added a simple random baseline script to validate environment step loops.
- Started writing reusable utilities for seeding, logging and configuration loading.

## May 2023

- Implemented the first PPO agent with an Actor-Critic MLP.
- Added rollout collection, GAE-style return computation and clipped policy updates.
- Introduced gradient clipping and observation normalisation for training stability.
- Added checkpoint save and load support for trained policies.

## June 2023

- Implemented the first DQN agent with a Q-network, target network and replay buffer.
- Added batch sampling, target updates and epsilon-greedy exploration.
- Created early synthetic data schemas for recommender systems and industrial scheduling.
- Added unit-test skeletons for environment, buffer and agent sanity checks.

## July 2023

- Built the robotics manipulation tutorial project.
- Added synthetic grasping tasks, object metadata and demonstration trajectories.
- Tuned the reward design around distance reduction, action cost and task success.
- Documented sim-to-real concerns, safety limits and fallback-controller requirements.

## August 2023

- Built the autonomous driving decision tutorial project.
- Added lane keeping, speed control, braking and lane-change actions.
- Added collision penalties and comfort costs to the reward function.
- Documented why learned behaviour policies must remain inside a safety-constrained stack.

## September 2023

- Built the recommender systems RL tutorial project.
- Added synthetic users, items and session interaction data.
- Implemented a DQN-based long-term engagement example.
- Added notes on feedback loops, exploration budgets and counterfactual evaluation.

## October 2023

- Built the financial trading RL tutorial project.
- Added synthetic OHLCV data, return features and transaction-cost assumptions.
- Implemented a PPO-based buy, hold and sell decision environment.
- Documented back-test leakage, regime shift, slippage and risk-adjusted evaluation.

## November 2023

- Built the industrial scheduling RL tutorial project.
- Added machine, job and operation datasets for a job-shop style setting.
- Implemented discrete scheduling actions and utilisation-based rewards.
- Documented hard-constraint handling and solver fallback requirements.

## December 2023

- Built the RLHF alignment toy project.
- Added prompts, candidate responses, reward-model scores and preference pairs.
- Implemented a PPO-style preference optimisation environment.
- Documented reward hacking, KL control, human review and rollback needs.

## January 2024

- Standardised all six project READMEs into a consistent tutorial format.
- Added train, eval and demo commands to every project.
- Verified that each random demo could run without PyTorch.
- Added CSV logging to training loops for lightweight experiment tracking.

## February 2024

- Added the top-level `doc/` folder with one background document per project.
- Wrote business context, RL modelling notes, experiment ideas and production risks.
- Added the top-level `data/` folder with synthetic datasets for all six projects.
- Added `data/manifest.json` to make the generated datasets discoverable.

## March 2024

- Started the production-grade RL framework as a separate package under `production_rl_framework/`.
- Defined the framework-level architecture: environments, buffers, networks, algorithms, trainers, evaluators and experiment tracking.
- Added Hydra/OmegaConf configuration files for algorithms, environments, logging and trainers.
- Added Docker, Docker Compose and CI/CD scaffolding.

## April 2024

- Implemented replay buffer modules for the production framework.
- Added standard replay, prioritised replay with a SumTree and N-step replay support.
- Added tests for SumTree lookup, replay sampling and save/load behaviour.
- Wrote initial notes for distributed actor-learner training.

## May 2024

- Implemented the production network module.
- Added MLP, CNN, ResNet encoder, Transformer encoder and recurrent encoders.
- Added actor, critic, value and Q-network heads.
- Added tests for network output shapes and basic forward passes.

## June 2024

- Implemented the production algorithm module.
- Added DQN with Double DQN, Dueling DQN, PER-compatible TD errors and target updates.
- Added PPO with GAE, clipped objective, entropy bonus and value loss.
- Added SAC with automatic entropy tuning and TD3 with delayed policy updates and target policy smoothing.

## July 2024

- Implemented the production trainer and evaluator.
- Added checkpoint save/resume, deterministic evaluation and model export entry points.
- Added TensorBoard, W&B and MLflow logger adapters.
- Added DDP hooks and Ray/IMPALA-style extension points for distributed rollouts.

## August 2024

- Added offline RL and multi-agent extension interfaces.
- Reserved interfaces for BC, CQL, IQL and TD3+BC.
- Reserved interfaces for MAPPO, QMIX and MADDPG.
- Added an algorithm registry so new algorithms can be added without changing the trainer core.

## September 2024

- Converted the full workspace to English using a Belgian/EU technical style.
- Rewrote the top-level tutorial README, project documentation, data README and manifest.
- Added simple English module notes/docstrings to Python files.
- Ran final validation: Chinese character scan, Python compilation and cleanup of generated cache folders.
