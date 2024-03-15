# Financial Trading RL Background

## 1. Industry Context

Financial markets are noisy, partially observable and non-stationary. RL can model trading as sequential position management, but it must treat costs, leakage and risk constraints as first-class concerns.

## 2. Business Value

The project is useful for execution research, portfolio rebalancing and market-making prototypes. It focuses on risk-adjusted learning rather than naive profit maximisation.

## 3. RL Modelling View

- State: structured observations from a simulator, log stream or business system.
- Action: the control, recommendation, trade, schedule or response choice available to the policy.
- Reward: a combination of task progress, business value, safety terms and long-term utility.
- Transition: the next state produced by the simulator, real system or logged replay.
- Discount factor: calibrated to the business horizon so that short-term and long-term results are balanced.

## 4. Data Notes

The synthetic data contains OHLCV prices and derived features. Real work should use cleaned market data, adjusted prices, order-book signals and audited transaction-cost models.

Data folder:

```text
data/financial_trading_rl/
```

## 5. Experiment Ideas

- Baseline: random policy, rule policy or supervised baseline.
- Improved policy: PPO with the project trainer.
- Ablations: remove reward shaping, remove normalisation, change exploration, change discount factor, change network width.
- Evaluation: report business metrics together with reward, not reward alone.

## 6. Production Risks

Back-test leakage, survivorship bias, underestimated slippage and regime shifts are the major failure modes. Production work needs walk-forward validation, stress tests and strict drawdown controls.

## 7. Integration Path

1. Validate the environment API with synthetic data.
2. Connect offline logs and replay-based evaluation.
3. Train in simulation or a sandbox before any production exposure.
4. Add safety checks, anomaly detection, model versioning and rollback.
5. Use a small controlled rollout before scaling traffic or operations.
