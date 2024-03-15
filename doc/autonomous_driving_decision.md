# Autonomous Driving Decision Background

## 1. Industry Context

Autonomous driving decision layers sit between perception, prediction and low-level control. They must handle time-limited choices such as braking, following, yielding and lane changing while respecting strict safety boundaries.

## 2. Business Value

The project is relevant to highway assistance, closed-site autonomy, simulation scoring and ADAS policy research. The learned policy optimises behaviour within a constrained sandbox rather than replacing safety rules.

## 3. RL Modelling View

- State: structured observations from a simulator, log stream or business system.
- Action: the control, recommendation, trade, schedule or response choice available to the policy.
- Reward: a combination of task progress, business value, safety terms and long-term utility.
- Transition: the next state produced by the simulator, real system or logged replay.
- Discount factor: calibrated to the business horizon so that short-term and long-term results are balanced.

## 4. Data Notes

The synthetic data contains driving scenarios and transition samples. Real systems would connect this schema to CARLA, nuPlan, Waymo-style motion logs or internal scenario replay tools.

Data folder:

```text
data/autonomous_driving_decision/
```

## 5. Experiment Ideas

- Baseline: random policy, rule policy or supervised baseline.
- Improved policy: PPO with the project trainer.
- Ablations: remove reward shaping, remove normalisation, change exploration, change discount factor, change network width.
- Evaluation: report business metrics together with reward, not reward alone.

## 6. Production Risks

Safety-critical systems must not explore freely in production. Training should use logs, simulation, rule-based shields, distribution-shift checks and formal scenario gates.

## 7. Integration Path

1. Validate the environment API with synthetic data.
2. Connect offline logs and replay-based evaluation.
3. Train in simulation or a sandbox before any production exposure.
4. Add safety checks, anomaly detection, model versioning and rollback.
5. Use a small controlled rollout before scaling traffic or operations.
