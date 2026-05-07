# Notes for reviewers and replicators

This artifact accompanies the calibration-benchmark paper. The notes
below address common reviewer questions ahead of time.

## Anonymisation

For double-blind review, run

```bash
sed -i 's/Md Israfeel/ANON/g; s/Israfeel/ANON/g; s/israfeel.us@gmail.com/anon@example.org/g' \
    README.md CITATION.cff paper/build_paper.js
git mv paper/Comparative_Study_RL_Maze_Navigation.docx paper/anon_submission.docx
```

before bundling the supplemental zip. The same regex covers the LICENSE
holder line.

## Reproducibility checklist

- All training is deterministic given a seed; the per-seed raw runs are
  cached under `results/raw/` and committed to the repo.
- `python experiments.py --aggregate` rebuilds every CSV and PNG without
  rerunning training.
- `paper/build_paper.js` reads only the CSVs and `metrics.json`, so any
  stat in the paper traces back to a specific cached run file.
- All wall-clock numbers were collected on a single CPU thread of an
  Intel-class x86-64 cloud sandbox running Linux 6.8 with NumPy 2.2; no
  GPU acceleration was used.

## Implementation transparency

The DQN implementation (MLP, Adam, replay, target network) is hand-written
in NumPy and lives in `maze_rl/dqn.py` (~210 lines). Three thin variants
in `maze_rl/baselines.py` isolate specific design choices:

- **LinearQAgent** — no hidden layer; isolates "depth" from "function
  approximation".
- **DoubleDQNAgent** — Double DQN target; isolates overestimation bias.
- **CoordDQNAgent** — 2-D normalised (row, col) input; isolates spatial
  generalisation.

A standard-framework replication (e.g. Stable-Baselines3) is the obvious
next step we did not include in this submission and is discussed in the
limitations section.

## Statistical reporting

`maze_rl/stats.py` provides bootstrap confidence intervals
(10 000 percentile resamples), Welch's two-sample t test (with closed-form
regularised incomplete beta — no SciPy dependency), and Cohen's d using
the pooled standard deviation. The same helpers power both the paper's
tables and the published CSVs.

## Compute budget

The full main study (5 algorithms × 3 mazes × 10 seeds, ~150 runs)
completes in roughly fifteen minutes on the hardware above when run
sequentially. The optimistic-init ablation and slip-probability sweep
each take roughly five minutes. No overnight job is required.
