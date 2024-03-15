# Industrial Scheduling RL Background

## 1. Industry Context

Factory scheduling is a multi-machine, multi-job and multi-constraint optimisation problem. Heuristics are robust, but they struggle with dynamic arrivals, faults and competing objectives.

## 2. Business Value

The project maps to job-shop scheduling, warehouse picking, compute scheduling and supply-chain resource allocation. It teaches how to evaluate throughput, lateness and utilisation together.

## 3. RL Modelling View

- State: structured observations from a simulator, log stream or business system.
- Action: the control, recommendation, trade, schedule or response choice available to the policy.
- Reward: a combination of task progress, business value, safety terms and long-term utility.
- Transition: the next state produced by the simulator, real system or logged replay.
- Discount factor: calibrated to the business horizon so that short-term and long-term results are balanced.

## 4. Data Notes

The synthetic data contains machines, jobs and operations. Real deployment would connect to MES, ERP or WMS logs and keep a hard constraint checker outside the learned policy.

Data folder:

```text
data/industrial_scheduling_rl/
```

## 5. Experiment Ideas

- Baseline: random policy, rule policy or supervised baseline.
- Improved policy: DQN with the project trainer.
- Ablations: remove reward shaping, remove normalisation, change exploration, change discount factor, change network width.
- Evaluation: report business metrics together with reward, not reward alone.

## 6. Production Risks

Hard constraints must not be left to reward penalties alone. Production systems need a feasibility checker, an explainable dispatch rule and a solver fallback.

## 7. Integration Path

1. Validate the environment API with synthetic data.
2. Connect offline logs and replay-based evaluation.
3. Train in simulation or a sandbox before any production exposure.
4. Add safety checks, anomaly detection, model versioning and rollback.
5. Use a small controlled rollout before scaling traffic or operations.
