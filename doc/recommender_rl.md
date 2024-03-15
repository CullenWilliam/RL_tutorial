# Recommender Systems RL Background

## 1. Industry Context

Classical recommender systems often optimise CTR or conversion for the next item. RL makes the session a sequence, so user fatigue, interest drift and retention can be represented directly.

## 2. Business Value

The project applies to video feeds, news, commerce, ads and learning platforms. It teaches how to connect recommendation actions to delayed user value rather than only immediate clicks.

## 3. RL Modelling View

- State: structured observations from a simulator, log stream or business system.
- Action: the control, recommendation, trade, schedule or response choice available to the policy.
- Reward: a combination of task progress, business value, safety terms and long-term utility.
- Transition: the next state produced by the simulator, real system or logged replay.
- Discount factor: calibrated to the business horizon so that short-term and long-term results are balanced.

## 4. Data Notes

The synthetic data contains user profiles, item metadata and interaction logs. Real deployment should add counterfactual evaluation, IPS or doubly robust estimators, and controlled online experiments.

Data folder:

```text
data/recommender_rl/
```

## 5. Experiment Ideas

- Baseline: random policy, rule policy or supervised baseline.
- Improved policy: DQN with the project trainer.
- Ablations: remove reward shaping, remove normalisation, change exploration, change discount factor, change network width.
- Evaluation: report business metrics together with reward, not reward alone.

## 6. Production Risks

Feedback loops can amplify popularity bias and unfair exposure. Online exploration needs guardrails, budgets, allow-lists and business safety metrics.

## 7. Integration Path

1. Validate the environment API with synthetic data.
2. Connect offline logs and replay-based evaluation.
3. Train in simulation or a sandbox before any production exposure.
4. Add safety checks, anomaly detection, model versioning and rollback.
5. Use a small controlled rollout before scaling traffic or operations.
