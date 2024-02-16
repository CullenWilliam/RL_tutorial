# Data Folder

This folder contains synthetic datasets for the six industrial reinforcement learning projects. The files are meant for:

- environment interface development
- replay buffer and offline dataset validation
- random-baseline and smoke-test runs
- documentation examples and schema alignment

The data is not real production data and must not be used for business decisions or live model deployment.

## Layout

```text
data/
  robotics_manipulation/
  autonomous_driving_decision/
  recommender_rl/
  financial_trading_rl/
  industrial_scheduling_rl/
  rlhf_alignment_toy/
  manifest.json
```

Each subfolder stores its main tables as CSV files, so they can be loaded with Pandas, PyTorch datasets, Ray Data or Spark.
