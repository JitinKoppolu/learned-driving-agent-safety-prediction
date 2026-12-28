# Predicting Crashes of Learned Driving Agents Under Traffic Changes

**Research project in progress**  
**Author:** Venkata Koppolu

## Overview

This project studies whether the input representation used by a crash predictor affects how well it generalizes when surrounding traffic changes. Experiments use reinforcement-learning driving agents in the HighwayEnv simulator and compare learned crash predictors with a time-to-collision (TTC) baseline.

The central research question is:

> When traffic changes, does a crash predictor become less reliable because it is learned, or because of the information it receives?

The study compares predictors trained using normal-traffic episodes and evaluated under normal traffic, aggressive-driver traffic, and increased traffic density. Changed-traffic episodes are not used to train the predictors.

## Research status

This repository contains the current experimental pipeline and preliminary simulation results. The work is ongoing. These findings do not establish performance or safety on real roads or in deployed autonomous vehicles.

## Experimental design

### Driving agents

- Simulator: `highway-fast-v0` from HighwayEnv.
- Observation: kinematic information for the ego vehicle and up to five nearby vehicles.
- Policy: Deep Q-Network (DQN), implemented with Stable-Baselines3.
- Five accepted agents are trained for 50,000 steps each, using different random seeds.
- Candidate agents are screened on separate normal-traffic drives; candidates outside the pre-specified crash-rate range are replaced before predictor training.

### Episodes and traffic conditions

Each selected agent contributes 7,000 recorded episodes: 2,400 nominal training episodes, 600 nominal threshold-tuning episodes, and 1,000 episodes in each of four evaluation conditions. The driving policy selects an action once per second; observations and action scores are recorded five times per second.

| Condition | Configuration |
|---|---|
| Normal | Default HighwayEnv traffic configuration |
| Aggressive | Other vehicles use `AggressiveVehicle` behavior |
| 1.25× density | Traffic density set to 1.25 |
| 1.5× density | Traffic density set to 1.5 |

The predictor training, threshold tuning, and evaluation episodes use separate episode seeds.

### Predictor inputs

| Predictor | Information provided |
|---|---|
| Raw | Relative vehicle positions and velocities from the agent's observation |
| Physics | Derived gaps, closing speeds, and TTC values for nearby vehicles, plus ego speed |
| Raw + action scores | Raw features plus the DQN action scores |
| Physics + action scores | Physics features plus the DQN action scores |
| Action scores only | DQN action scores only |
| TTC rule | A non-learned TTC baseline using the lead vehicle in the ego lane |

The physics features are calculated from the same underlying observation used by the raw predictor. This comparison therefore tests the effect of representation rather than adding a separate source of road information.

### Evaluation

The study evaluates warning windows 2–3, 3–4, and 5–6 seconds before a crash. The main outcome is the difference in ranking AUC between the physics and raw predictors at the 2–3-second warning window in 1.25× traffic density.

Other reported measures include:

- **Ranking AUC:** how well observations in the pre-crash window rank above safe observations.
- **False-alarm rate:** the share of safe observations flagged using an alarm threshold tuned on nominal validation data to target a 5% false-alarm rate.
- **Crash-capture rate:** the share of crashes for which at least one warning occurs in the specified lead-time window.
- **Crash capture after threshold reset:** crash capture after re-tuning the alarm threshold within the evaluation condition. This is a secondary, condition-specific diagnostic and is distinct from the fixed-threshold result.

## Preliminary results

The committed full-run CSV contains 360 rows: five agents × three warning horizons × six predictors × four traffic conditions. `results/full_run/results.csv` preserves the per-agent measurements; `results/full_run/agents.csv` records the five selected agents and their independent screening crash rates.

At the 2–3-second warning window, the mean ranking AUCs across the five agents were:

| Traffic condition | Physics AUC | Raw AUC | Physics − raw |
|---|---:|---:|---:|
| Normal | 0.924 | 0.914 | +0.010 |
| Aggressive | 0.911 | 0.891 | +0.021 |
| 1.25× density | 0.892 | 0.870 | +0.021 |
| 1.5× density | 0.859 | 0.804 | +0.056 |

For the pre-specified main comparison (1.25× density), the mean physics-minus-raw AUC difference was **+0.0215** (95% interval approximately **+0.010 to +0.033**), with a positive difference for all five agents. At 1.5× density, the difference was larger, but the number of crash-free episodes was lower; this makes the densest-condition false-alarm estimates less stable.

The main interpretation is limited: physics-based inputs reduced the observed loss in ranking performance relative to raw inputs, but did not eliminate the degradation as traffic density increased. These are preliminary results from a small number of agents in one simulated highway environment.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── study.py
├── 1_train_agents.py
├── 2_record_drives.py
├── 3_compare_predictors.py
└── results/
    └── full_run/
        ├── README.md
        ├── agents.csv
        └── results.csv
```

## Setup

Use a dedicated virtual environment. Install the dependencies listed in `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The pipeline uses PyTorch and multiprocessing. Runtime and memory requirements depend on the number of workers and the experiment size.

## Run the pipeline

Run the scripts from the repository root, in order.

### 1. Train and screen driving agents

```bash
python 1_train_agents.py --quick
```

The `--quick` option trains a small number of short-run agents to check that the pipeline is wired correctly. It is not the research experiment; do not report quick-run results as study findings. For the full training configuration, run:

```bash
python 1_train_agents.py
```

### 2. Record driving episodes

```bash
python 2_record_drives.py --quick
```

For the full experiment, run:

```bash
python 2_record_drives.py
```

### 3. Compare predictors

```bash
python 3_compare_predictors.py --quick
```

For the full experiment, run:

```bash
python 3_compare_predictors.py
```

The full run is computationally intensive. Training and recording scripts can resume completed work. If settings in `study.py` change, remove the relevant generated run directory before restarting so outputs from different configurations are not mixed.

## Generated data and included results

The full experiment creates trained agent checkpoints, per-episode `.npz` recordings, `agents.csv`, and `results.csv` under `full_run/`. The raw episode recordings in the supplied archive total approximately 358 MB, so they are not committed here. The exploratory `quick_run/` outputs are also omitted because they are pipeline checks rather than the main experiment.

The curated full-run summary files are included under `results/full_run/` so readers can inspect the per-agent metrics without downloading the full set of episode recordings or rerunning the simulations. Reproducing the full analysis from scratch requires running the pipeline in order.

## Limitations and next steps

Current limitations include:

- A single simulated highway environment is used; results do not establish performance on real roads.
- The analysis uses five agents, so agent-level uncertainty estimates are based on a small sample.
- At high density, fewer episodes remain crash-free, limiting the stability of false-alarm estimates.
- The current TTC baseline does not include an acceleration-based variant.
- Agent driving quality and the tested traffic configurations may affect how broadly the findings generalize.

Planned next steps include examining the contribution of neighboring-lane features, adding an acceleration-aware TTC baseline, testing stronger driving agents, and assessing whether the findings hold in another scenario.

## Research attribution

This repository documents an ongoing project and currently lists the author only. Research supervision, affiliation, and any future publication details will be added only when they are confirmed and approved for disclosure.
