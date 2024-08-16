from __future__ import annotations

"""Localise project documentation and add simple English code notes."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

PROJECTS = [
    {
        "slug": "robotics_manipulation",
        "title": "Robotics Manipulation",
        "purpose": "Train a robot arm policy for reaching and grasping under noisy dynamics.",
        "algorithm": "PPO",
        "stack": "Continuous-control environment, Actor-Critic networks, rollout buffer, PyTorch trainer",
        "learn": "continuous control, reward shaping, action smoothing, success-rate evaluation",
        "background": "Industrial robot arms are moving from fixed teach-and-repeat cells to flexible production lines with smaller batches and more object variation. Reinforcement learning is useful when contact, object pose and sensor noise make hand-written control rules costly to maintain.",
        "value": "The project represents grasping, pick-and-place and light assembly workflows. It teaches how to keep a learned controller behind clear safety limits while still optimising task success and completion time.",
        "data": "The synthetic data contains object metadata, grasp tasks and demonstration trajectories. In a real Belgian or EU industrial setting this would usually be replaced with MuJoCo, Isaac Sim, RGB-D logs and force/torque telemetry.",
        "risk": "The main risks are the sim-to-real gap, reward hacking, unstable contact dynamics and unsafe actions. A production deployment should use action limits, a safety controller and a conservative fallback policy.",
    },
    {
        "slug": "autonomous_driving_decision",
        "title": "Autonomous Driving Decision",
        "purpose": "Learn a behaviour policy for keeping lane, braking, accelerating and lane changing.",
        "algorithm": "PPO",
        "stack": "Discrete-action driving environment, policy-gradient updates, safety penalties, PyTorch trainer",
        "learn": "closed-loop decision making, comfort rewards, collision penalties, scenario evaluation",
        "background": "Autonomous driving decision layers sit between perception, prediction and low-level control. They must handle time-limited choices such as braking, following, yielding and lane changing while respecting strict safety boundaries.",
        "value": "The project is relevant to highway assistance, closed-site autonomy, simulation scoring and ADAS policy research. The learned policy optimises behaviour within a constrained sandbox rather than replacing safety rules.",
        "data": "The synthetic data contains driving scenarios and transition samples. Real systems would connect this schema to CARLA, nuPlan, Waymo-style motion logs or internal scenario replay tools.",
        "risk": "Safety-critical systems must not explore freely in production. Training should use logs, simulation, rule-based shields, distribution-shift checks and formal scenario gates.",
    },
    {
        "slug": "recommender_rl",
        "title": "Recommender Systems RL",
        "purpose": "Optimise long-term session engagement instead of one-step click probability.",
        "algorithm": "DQN",
        "stack": "User/item CSV data, discrete actions, replay buffer, Q-network, PyTorch trainer",
        "learn": "off-policy learning, feedback loops, exploration budget, long-term reward design",
        "background": "Classical recommender systems often optimise CTR or conversion for the next item. RL makes the session a sequence, so user fatigue, interest drift and retention can be represented directly.",
        "value": "The project applies to video feeds, news, commerce, ads and learning platforms. It teaches how to connect recommendation actions to delayed user value rather than only immediate clicks.",
        "data": "The synthetic data contains user profiles, item metadata and interaction logs. Real deployment should add counterfactual evaluation, IPS or doubly robust estimators, and controlled online experiments.",
        "risk": "Feedback loops can amplify popularity bias and unfair exposure. Online exploration needs guardrails, budgets, allow-lists and business safety metrics.",
    },
    {
        "slug": "financial_trading_rl",
        "title": "Financial Trading RL",
        "purpose": "Train a policy for buy, hold and sell decisions with transaction costs.",
        "algorithm": "PPO",
        "stack": "Time-series features, synthetic OHLCV data, PnL rewards, risk penalties, PyTorch trainer",
        "learn": "non-stationary data, transaction costs, drawdown risk, walk-forward thinking",
        "background": "Financial markets are noisy, partially observable and non-stationary. RL can model trading as sequential position management, but it must treat costs, leakage and risk constraints as first-class concerns.",
        "value": "The project is useful for execution research, portfolio rebalancing and market-making prototypes. It focuses on risk-adjusted learning rather than naive profit maximisation.",
        "data": "The synthetic data contains OHLCV prices and derived features. Real work should use cleaned market data, adjusted prices, order-book signals and audited transaction-cost models.",
        "risk": "Back-test leakage, survivorship bias, underestimated slippage and regime shifts are the major failure modes. Production work needs walk-forward validation, stress tests and strict drawdown controls.",
    },
    {
        "slug": "industrial_scheduling_rl",
        "title": "Industrial Scheduling RL",
        "purpose": "Learn dispatching decisions for jobs, machines and constrained production resources.",
        "algorithm": "DQN",
        "stack": "Job-shop style CSV data, discrete scheduling actions, replay buffer, Q-network",
        "learn": "resource allocation, constraint-aware rewards, utilisation metrics, dispatching baselines",
        "background": "Factory scheduling is a multi-machine, multi-job and multi-constraint optimisation problem. Heuristics are robust, but they struggle with dynamic arrivals, faults and competing objectives.",
        "value": "The project maps to job-shop scheduling, warehouse picking, compute scheduling and supply-chain resource allocation. It teaches how to evaluate throughput, lateness and utilisation together.",
        "data": "The synthetic data contains machines, jobs and operations. Real deployment would connect to MES, ERP or WMS logs and keep a hard constraint checker outside the learned policy.",
        "risk": "Hard constraints must not be left to reward penalties alone. Production systems need a feasibility checker, an explainable dispatch rule and a solver fallback.",
    },
    {
        "slug": "rlhf_alignment_toy",
        "title": "LLM Alignment / RLHF",
        "purpose": "Simulate preference optimisation with prompts, candidate responses and reward scores.",
        "algorithm": "PPO",
        "stack": "Prompt/response preference data, reward-model scores, PPO-style policy optimisation",
        "learn": "preference learning, KL risk, reward hacking, alignment evaluation",
        "background": "RLHF converts human preference data into reward-model signals and then optimises a language-model policy. It is used when supervised fine-tuning cannot fully capture helpfulness, safety and preference ranking.",
        "value": "The project is relevant to assistants, customer support, coding tools and enterprise QA. It teaches the mechanics of preference rewards without requiring a large language model.",
        "data": "The synthetic data contains prompts, candidate responses and preference pairs. Real pipelines need careful labelling guidelines, audit samples, red-team data and online evaluation.",
        "risk": "A policy may exploit reward-model weaknesses, leading to reward hacking, mode collapse or degraded safety. Production pipelines need KL control, mixed rewards, human review and rollback.",
    },
]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")


def rewrite_readmes() -> None:
    rows = "\n".join(
        f"| `{p['slug']}` | {p['purpose']} | {p['algorithm']} | {p['stack']} | {p['learn']} |"
        for p in PROJECTS
    )
    commands = "\n\n".join(
        f"### {p['title']}\n\nPurpose: {p['purpose']}\n\n```bash\ncd {p['slug']}\npython scripts/demo.py\npython scripts/train.py --config configs/default.yaml\npython scripts/eval.py --config configs/default.yaml --checkpoint checkpoints/latest.pt\n```"
        for p in PROJECTS
    )
    write(
        ROOT / "README.md",
        f"""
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
{rows}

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

{commands}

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
""",
    )
    write(
        ROOT / "RUN_ALL.md",
        """
# RL Industrial Applications Workspace

Start with the tutorial homepage:

```bash
README.md
```

Useful entry points:

```bash
doc/README.md
data/README.md
production_rl_framework/README.md
```
""",
    )


def rewrite_docs() -> None:
    index_rows = "\n".join(
        f"| {p['title']} | [{p['slug']}.md]({p['slug']}.md) | `data/{p['slug']}/` |"
        for p in PROJECTS
    )
    write(
        ROOT / "doc" / "README.md",
        f"""
# Project Documentation Index

This folder describes the background, modelling choices, data assumptions, experiment ideas and production risks for the six reinforcement learning projects.

| Project | Document | Data Folder |
|---|---|---|
{index_rows}
""",
    )
    for p in PROJECTS:
        write(
            ROOT / "doc" / f"{p['slug']}.md",
            f"""
# {p['title']} Background

## 1. Industry Context

{p['background']}

## 2. Business Value

{p['value']}

## 3. RL Modelling View

- State: structured observations from a simulator, log stream or business system.
- Action: the control, recommendation, trade, schedule or response choice available to the policy.
- Reward: a combination of task progress, business value, safety terms and long-term utility.
- Transition: the next state produced by the simulator, real system or logged replay.
- Discount factor: calibrated to the business horizon so that short-term and long-term results are balanced.

## 4. Data Notes

{p['data']}

Data folder:

```text
data/{p['slug']}/
```

## 5. Experiment Ideas

- Baseline: random policy, rule policy or supervised baseline.
- Improved policy: {p['algorithm']} with the project trainer.
- Ablations: remove reward shaping, remove normalisation, change exploration, change discount factor, change network width.
- Evaluation: report business metrics together with reward, not reward alone.

## 6. Production Risks

{p['risk']}

## 7. Integration Path

1. Validate the environment API with synthetic data.
2. Connect offline logs and replay-based evaluation.
3. Train in simulation or a sandbox before any production exposure.
4. Add safety checks, anomaly detection, model versioning and rollback.
5. Use a small controlled rollout before scaling traffic or operations.
""",
        )


def rewrite_data_docs() -> None:
    manifest = {
        "generated_by": "localise_workspace_to_english.py",
        "locale_style": "Belgian/EU technical English",
        "seed": 20260620,
        "projects": [
            {
                "slug": p["slug"],
                "name": p["title"],
                "algorithm": p["algorithm"],
                "doc": f"doc/{p['slug']}.md",
                "data_dir": f"data/{p['slug']}/",
            }
            for p in PROJECTS
        ],
        "note": "Synthetic data for development, smoke tests, offline pipeline prototyping and documentation examples. It is not production ground truth.",
    }
    write(ROOT / "data" / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    write(
        ROOT / "data" / "README.md",
        """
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
""",
    )


def rewrite_source_markdown() -> None:
    write(
        ROOT / "rl_industrial_applications.md",
        """
# Industrial Reinforcement Learning Application Overview

Reinforcement learning is used for sequential decision-making problems where uncertainty, delayed reward and dynamic systems make fixed rules hard to maintain.

Typical industrial domains include robotics, autonomous driving, game simulation, recommender systems, financial trading, industrial scheduling and LLM alignment.

## 1. Robotics Manipulation

Industrial robots need accurate grasping, adaptation to object variation and lower manual programming effort. PPO, SAC and DDPG are common choices, usually trained first in simulation and later transferred with safety checks.

Validation metrics include success rate, task completion time and stability.

## 2. Autonomous Driving Decision Systems

Autonomous driving requires real-time choices such as accelerating, braking, lane changing and following. RL can optimise the behaviour policy inside a safety-constrained stack.

Validation metrics include collision rate, comfort score and driving score.

## 3. Recommender Systems

RL extends recommender systems beyond one-step CTR prediction by optimising long-term engagement, retention and user satisfaction.

Validation metrics include CTR uplift, retention rate and session length.

## 4. Financial Trading

Markets are noisy and non-stationary. RL can model portfolio allocation, execution and market-making as sequential decisions, but must include transaction costs and risk controls.

Validation metrics include Sharpe ratio, maximum drawdown and profit factor.

## 5. Industrial Scheduling

Factories and logistics systems must assign jobs to resources under time, capacity and priority constraints. RL can learn dispatching policies for dynamic scheduling.

Validation metrics include throughput, latency and utilisation rate.

## 6. LLM Alignment / RLHF

RLHF uses preference data and reward models to optimise helpfulness, harmlessness and truthfulness while controlling policy drift.

Validation metrics include preference win rate, human score and safety regression checks.

## Summary

The practical value of reinforcement learning is to optimise long-term decisions in uncertain systems while keeping safety, evaluation and deployment controls explicit.
""",
    )


def rewrite_doc_generator() -> None:
    """Keep the documentation generator English-only for future regeneration."""
    write(
        ROOT / "generate_project_docs_data.py",
        '''
from __future__ import annotations

from localise_workspace_to_english import rewrite_data_docs, rewrite_docs


def main() -> None:
    """Regenerate English documentation and data metadata."""
    rewrite_docs()
    rewrite_data_docs()


if __name__ == "__main__":
    main()
''',
    )


def add_module_docstrings() -> None:
    for path in sorted(ROOT.rglob("*.py")):
        if path.name == "localise_workspace_to_english.py":
            continue
        text = path.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        doc = f'"""Simple English notes for `{rel}`."""\n'
        if text.startswith("from __future__ import annotations\n"):
            text = text.replace(
                "from __future__ import annotations\n",
                f"from __future__ import annotations\n\n{doc}",
                1,
            )
        else:
            text = doc + text
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    rewrite_readmes()
    rewrite_docs()
    rewrite_data_docs()
    rewrite_source_markdown()
    rewrite_doc_generator()
    add_module_docstrings()


if __name__ == "__main__":
    main()
