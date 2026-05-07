# A Reinforcement Learning Calibration Benchmark of Tabular Q-Learning and One-Hot DQN on Enumerable Maze Navigation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![NumPy only](https://img.shields.io/badge/dependencies-numpy%20%2B%20matplotlib-brightgreen)](requirements.txt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20075861.svg)](https://doi.org/10.5281/zenodo.20075861)

A self-contained, NumPy-only **calibration benchmark** comparing
**tabular Q-Learning**, **one-hot DQN**, **Double DQN**, a **linear one-hot
Q-network**, and a **coordinate-input DQN** on grid-world maze navigation
tasks of increasing difficulty.

See [`RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md) for the GitHub +
Zenodo publishing workflow and [`CHANGELOG.md`](CHANGELOG.md) for
version history.

The repository accompanies the paper of the same name (see
`paper/Comparative_Study_RL_Maze_Navigation.pdf`) and produces every
figure and number reported there. There are no third-party deep-learning
dependencies — the DQN implementation (MLP, backpropagation, replay
buffer, target network, Adam) is written by hand in NumPy so that the
training pipeline is fully auditable.

## Repository layout

```
maze_rl/
    env.py          Discrete grid-world maze environment (3 layouts; slip_prob)
    q_learning.py   Tabular Q-Learning agent
    dqn.py          DQN agent: NumPy MLP + replay + target network + Adam
    train.py        Generic training loop with periodic greedy evaluation
    utils.py        Smoothing, AUC, threshold-crossing helpers
    stats.py        Bootstrap CIs, Welch's t (NumPy-only), Cohen's d
scripts/
    ablation_optimistic_init.py  Sweep DQN b2 on large_10x10_traps
    sweep_slip.py                Sweep slip_prob on medium_8x8
experiments.py      Runs the main 10-seed study (idempotent, chunkable)
results/raw/        Per-seed JSON cache (resume-friendly)
results/            metrics.json, summary.csv, welch.csv, ablation_*.csv,
                    sweep_*.csv, learning-curve and ablation plots
paper/              Final research paper (.pdf) and build_paper.js (regenerates the source .docx)
```

## Quickstart

```bash
python -m pip install -r requirements.txt

# Smoke test (~10 s)
python experiments.py --quick

# Full main study (10 seeds × 3 mazes × 2 algos, ~5 min total).
# Idempotent: cached raw runs under results/raw/ are skipped on rerun.
python experiments.py

# Re-aggregate without rerunning training
python experiments.py --aggregate

# Ablations
python scripts/ablation_optimistic_init.py    # DQN b2 sweep on large maze
python scripts/sweep_slip.py                   # stochastic-dynamics sweep
```

## Algorithms

* **Q-Learning** (Watkins, 1989): off-policy TD control on a tabular
  Q-function with a linear epsilon schedule.
* **DQN** (Mnih et al., 2015): a two-layer ReLU MLP that maps a one-hot
  state encoding to Q-values, trained with experience replay and a
  periodically synchronised target network. Adam optimiser, gradient
  clipping at 1.0.

## Mazes

Three deterministic grid-worlds of growing difficulty, defined in
`maze_rl/env.py`:

| Key                  | Size  | Walls | Traps | Optimal path |
|----------------------|-------|------:|------:|-------------:|
| `small_5x5`          | 5×5   | small |   0   | 8            |
| `medium_8x8`         | 8×8   | many  |   0   | 14           |
| `large_10x10_traps`  | 10×10 | many  |   2   | 18           |

(Optimal path is the BFS-shortest length on free cells.)

## Reproducibility

Every run uses a per-seed `numpy.random.Generator`. The main study uses
seeds 0-9 (`experiments.SEEDS`); the optimistic-init ablation and
slip-probability sweep use seeds 0-4. Tables and bar charts report
95% percentile bootstrap confidence intervals over 10 000 resamples
(`maze_rl/stats.bootstrap_ci`). Cross-algorithm comparisons use
Welch's two-sample t test with Welch-Satterthwaite degrees of freedom
and Cohen's d effect sizes (`maze_rl/stats.welch_t`). No SciPy
dependency: the t -> p conversion uses a closed-form regularised
incomplete beta function. Per-seed training budgets and default DQN
hyperparameters live in `experiments.py` and `maze_rl/dqn.py`
respectively.

## Git history

A complete git history (one commit on `main`) is included as a bundle
file in the project root. To clone it locally:

```bash
git clone maze_rl_repo.bundle maze_rl_repo
cd maze_rl_repo
```

## Citation

If you use this code, please cite the accompanying paper:

> *A Reinforcement Learning Calibration Benchmark of Tabular Q-Learning
> and One-Hot DQN on Enumerable Maze Navigation*, Md Israfeel,
> Department of Electrical and Computer Engineering, University of
> Central Florida (UCF), Orlando, FL 32816, USA, 2026.
> DOI: https://doi.org/10.5281/zenodo.20075861
> Code: https://github.com/israfeelmasum/maze-rl-calibration-benchmark
