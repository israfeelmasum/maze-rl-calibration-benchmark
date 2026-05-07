# Changelog

All notable changes are recorded here. Versions follow semantic versioning;
each tagged GitHub release auto-archives to Zenodo (see `.zenodo.json`).

## [2.1.2] — 2026-05-07

### Changed

- Canonical paper artifact is now the **PDF** (`Comparative_Study_RL_Maze_Navigation.pdf`)
  rather than the `.docx`. The PDF travels better across platforms and is
  what arXiv / TMLR / OpenReview submissions expect.
- The `.docx` file remains regenerable from `paper/build_paper.js`
  (`node build_paper.js` produces it from the live experimental data).

## [2.1.0] — 2026-05-07

### Changed

- Title broadened to *A Reinforcement Learning Calibration Benchmark of
  Tabular Q-Learning and One-Hot DQN on Enumerable Maze Navigation* —
  the lead phrase now signals the field explicitly for indexing.
- Author block restyled in the standard NeurIPS/TMLR convention: name,
  affiliation, contact email, and a dedicated bold "Code:" line linking
  to the GitHub repository.
- Appendix A links the GitHub repository explicitly rather than the
  earlier vague "project repository alongside this paper" phrasing.

## [2.0.0] — 2026-05-07

### Added

- `maze_rl/baselines.py`: `LinearQAgent` (no hidden layer), `DoubleDQNAgent`,
  `CoordDQNAgent` (2-D coordinate input). Three thin variants of the headline
  DQN that isolate depth, overestimation bias, and representation respectively.
- `maze_rl/stats.py`: percentile bootstrap (10 000 resamples), Welch's
  two-sample *t* test (NumPy-only, no SciPy dependency), and Cohen's *d*.
- `scripts/ablation_optimistic_init.py`: 5-point sweep of DQN's output bias
  with per-seed scatter overlay.
- `scripts/sweep_slip.py`: 4-point sweep of the maze's slip probability.
- `scripts/plot_algos.py`: cross-maze algorithmic-ablation summary figure.
- `CITATION.cff`, `.zenodo.json`, `NOTES_FOR_REVIEWERS.md` for archival
  friendliness and double-blind anonymisation.

### Changed

- Main study expanded from 3 to 10 seeds per cell.
- All headline numbers now reported with 95% percentile bootstrap CIs.
- Cross-algorithm comparisons report Welch's *t*, *df*, *p*, and Cohen's *d*.
- Optimistic-init ablation expanded to 10 seeds × 5 values; a persistent
  ~10% seed-collapse zone surfaces at b₂ ∈ {0.1, 0.2}.
- Slip-probability sweep expanded to 10 seeds × 4 values × 2 algorithms; the
  Q-Learning vs DQN curves cross between slip = 0.05 and 0.10.
- Paper retitled, abstract and conclusion rewritten as a calibration
  benchmark. Wall-clock claim narrowed to artifact-specific.
- Related work expanded with Agarwal et al. 2021 (*Statistical Precipice*),
  Raffin et al. 2021 (Stable-Baselines3), Patterson et al. 2024 (CHTB).

## [1.0.0] — 2026-05-07

Initial release: tabular Q-Learning vs. one-hot DQN on three mazes
(small/medium/large), 3 seeds, conference-style write-up.
