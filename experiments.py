"""Run the calibration study and save all artifacts.

We deliberately split the run loop and the aggregation step. Each
(layout, algo, seed) tuple is a single ``run_one`` call that writes its
raw output to ``results/raw/{layout}_{algo}_seed{N}.json`` and is
*idempotent*: if the file already exists, the tuple is skipped. This
lets the full 10-seed study be chunked across many short shell calls
without accidentally rerunning anything.

After all raw files are present, ``aggregate.py`` (or the ``--aggregate``
flag here) folds them into ``metrics.json``, ``summary.csv``, and the
plot files using bootstrap confidence intervals.

Usage::

    python experiments.py --seeds 0 1 2          # run a chunk
    python experiments.py --layouts small_5x5    # one layout
    python experiments.py --aggregate            # final aggregation step
    python experiments.py --quick                # smoke run, 2 seeds, all layouts
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from maze_rl.env import MazeEnv
from maze_rl.q_learning import QLearningAgent, QLearningConfig
from maze_rl.dqn import DQNAgent, DQNConfig
from maze_rl.baselines import (LinearQAgent, DoubleDQNAgent, CoordDQNAgent,
                               parameter_count)
from maze_rl.train import train, evaluate
from maze_rl.utils import mean_std_curves, auc, first_threshold_step
from maze_rl.stats import bootstrap_ci, welch_t


SEEDS = list(range(10))
RESULTS_DIR = "results"
RAW_DIR = os.path.join(RESULTS_DIR, "raw")

LAYOUT_BUDGETS = {
    "small_5x5":         dict(total_steps=6_000,  eval_every=300),
    "medium_8x8":        dict(total_steps=12_000, eval_every=500),
    "large_10x10_traps": dict(total_steps=16_000, eval_every=800),
}


def make_env_factory(layout: str, slip: float = 0.0):
    def factory(seed=None):
        return MazeEnv(layout=layout, max_steps=200, slip_prob=slip, seed=seed)
    return factory


def run_one(algo: str, layout: str, seed: int, budget: dict,
            slip: float = 0.0, dqn_overrides: dict = None) -> dict:
    """Train one agent and return the raw per-seed result."""
    env_factory = make_env_factory(layout, slip=slip)
    sample_env = env_factory()
    if algo == "qlearning":
        agent = QLearningAgent(
            sample_env.n_states, sample_env.n_actions,
            QLearningConfig(eps_decay_steps=int(budget["total_steps"] * 0.5)),
            seed=seed,
        )
    elif algo in ("dqn", "double_dqn", "linear_q", "coord_dqn"):
        cfg_kwargs = dict(eps_decay_steps=int(budget["total_steps"] * 0.7))
        if dqn_overrides:
            cfg_kwargs.update(dqn_overrides)
        cfg = DQNConfig(**cfg_kwargs)
        if algo == "dqn":
            agent = DQNAgent(sample_env.n_states, sample_env.n_actions,
                             cfg, seed=seed)
        elif algo == "double_dqn":
            agent = DoubleDQNAgent(sample_env.n_states, sample_env.n_actions,
                                   cfg, seed=seed)
        elif algo == "linear_q":
            agent = LinearQAgent(sample_env.n_states, sample_env.n_actions,
                                 cfg, seed=seed)
        elif algo == "coord_dqn":
            agent = CoordDQNAgent(sample_env.height, sample_env.width,
                                  sample_env.n_actions, cfg, seed=seed)
    else:
        raise ValueError(algo)

    res = train(env_factory, agent,
                total_steps=budget["total_steps"],
                eval_every=budget["eval_every"],
                eval_episodes=20, verbose=False)
    final_ret, final_succ, final_len = evaluate(env_factory, agent, episodes=100)
    optimal = sample_env.shortest_path_length()
    n_params = parameter_count(agent)
    n_grad_steps = getattr(agent, "steps", 0)
    return {
        "layout": layout, "algo": algo, "seed": seed,
        "slip": slip, "dqn_overrides": dqn_overrides or {},
        "n_params": int(n_params), "n_grad_steps": int(n_grad_steps),
        "eval_steps": list(map(int, res.eval_steps)),
        "eval_returns": list(map(float, res.eval_returns)),
        "eval_success_rate": list(map(float, res.eval_success_rate)),
        "eval_lengths": list(map(float, res.eval_lengths)),
        "wall_time_s": res.wall_time_s,
        "total_env_steps": res.total_env_steps,
        "final_return": final_ret,
        "final_success_rate": final_succ,
        "final_length": final_len,
        "optimal_length": int(optimal),
        "auc_success": float(auc(res.eval_success_rate)),
        "step_to_95pct_success": int(first_threshold_step(
            res.eval_steps, res.eval_success_rate, 0.95)),
        "step_to_80pct_success": int(first_threshold_step(
            res.eval_steps, res.eval_success_rate, 0.80)),
    }


def raw_path(layout: str, algo: str, seed: int, tag: str = "main") -> str:
    return os.path.join(RAW_DIR, f"{tag}__{layout}__{algo}__seed{seed}.json")


def run_chunk(layouts, algos, seeds, budgets, tag="main",
              slip=0.0, dqn_overrides=None):
    os.makedirs(RAW_DIR, exist_ok=True)
    n_done = n_skip = 0
    t0 = time.time()
    for layout in layouts:
        budget = budgets[layout]
        for algo in algos:
            for seed in seeds:
                p = raw_path(layout, algo, seed, tag)
                if os.path.exists(p):
                    n_skip += 1
                    continue
                print(f"[{tag}] {layout:18s} {algo:10s} seed={seed} budget={budget['total_steps']}", flush=True)
                r = run_one(algo, layout, seed, budget,
                            slip=slip, dqn_overrides=dqn_overrides)
                with open(p, "w") as f:
                    json.dump(r, f)
                n_done += 1
    print(f"chunk done: {n_done} new run(s), {n_skip} skipped, {time.time()-t0:.1f}s",
          flush=True)


def _curve_arr(runs, key):
    return np.array([r[key] for r in runs], dtype=np.float64)


def aggregate_runs(runs: List[dict]) -> dict:
    if not runs:
        return {}
    eval_steps = runs[0]["eval_steps"]
    rets = _curve_arr(runs, "eval_returns")
    sr = _curve_arr(runs, "eval_success_rate")
    ln = _curve_arr(runs, "eval_lengths")
    final_succ = [r["final_success_rate"] for r in runs]
    final_ret  = [r["final_return"]       for r in runs]
    final_len  = [r["final_length"]       for r in runs]
    wall       = [r["wall_time_s"]        for r in runs]
    auc_v      = [r["auc_success"]        for r in runs]
    s95        = [r["step_to_95pct_success"] for r in runs]
    s80        = [r["step_to_80pct_success"] for r in runs]
    point_lo_hi = lambda x: bootstrap_ci(x)
    return {
        "n_seeds": len(runs),
        "eval_steps": list(map(int, eval_steps)),
        "return_mean": rets.mean(axis=0).tolist(),
        "return_std":  rets.std(axis=0).tolist(),
        "success_mean": sr.mean(axis=0).tolist(),
        "success_std":  sr.std(axis=0).tolist(),
        "length_mean": ln.mean(axis=0).tolist(),
        "length_std":  ln.std(axis=0).tolist(),
        "final_success":   point_lo_hi(final_succ),
        "final_return":    point_lo_hi(final_ret),
        "final_length":    point_lo_hi(final_len),
        "wall_time":       point_lo_hi(wall),
        "auc_success":     point_lo_hi(auc_v),
        "step_to_95pct":   point_lo_hi(s95),
        "step_to_80pct":   point_lo_hi(s80),
        "raw_step_to_95": s95,
        "raw_auc": auc_v,
        "raw_wall": wall,
        "optimal_length": runs[0]["optimal_length"],
    }


def load_runs(layout, algo, tag="main"):
    out = []
    if not os.path.isdir(RAW_DIR):
        return out
    for fn in sorted(os.listdir(RAW_DIR)):
        if fn.startswith(f"{tag}__{layout}__{algo}__seed"):
            with open(os.path.join(RAW_DIR, fn)) as f:
                out.append(json.load(f))
    return out


def aggregate_all(layouts, algos, tag="main"):
    results: Dict[str, Dict[str, dict]] = {}
    for layout in layouts:
        results[layout] = {}
        for algo in algos:
            runs = load_runs(layout, algo, tag)
            results[layout][algo] = aggregate_runs(runs)
    return results


def welch_table(layouts, tag="main"):
    """Pairwise Welch's t test (Q-Learning vs DQN) for the headline metrics."""
    rows = []
    for layout in layouts:
        ql = load_runs(layout, "qlearning", tag)
        dq = load_runs(layout, "dqn", tag)
        if not ql or not dq:
            continue
        for metric in ("step_to_95pct_success", "auc_success", "wall_time_s"):
            res = welch_t([r[metric] for r in ql], [r[metric] for r in dq])
            rows.append({"layout": layout, "metric": metric, **res,
                         "n_ql": len(ql), "n_dqn": len(dq)})
    return rows


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

ALGO_COLORS = {"qlearning": "#1f77b4", "dqn": "#d62728"}
ALGO_LABELS = {"qlearning": "Q-Learning", "dqn": "DQN"}


def plot_curve(ax, agg, key_mean, key_std, label, color):
    if not agg:
        return
    x = np.asarray(agg["eval_steps"])
    m = np.asarray(agg[key_mean])
    s = np.asarray(agg[key_std])
    ax.plot(x, m, label=label, color=color, linewidth=2)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2)


def plot_layout(layout, results, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for algo in ("qlearning", "dqn"):
        agg = results[layout].get(algo)
        if not agg:
            continue
        plot_curve(axes[0], agg, "return_mean", "return_std", ALGO_LABELS[algo], ALGO_COLORS[algo])
        plot_curve(axes[1], agg, "success_mean", "success_std", ALGO_LABELS[algo], ALGO_COLORS[algo])
        plot_curve(axes[2], agg, "length_mean", "length_std", ALGO_LABELS[algo], ALGO_COLORS[algo])
    axes[0].set_title("Greedy episodic return"); axes[0].set_xlabel("Environment steps"); axes[0].set_ylabel("Return")
    axes[1].set_title("Greedy success rate"); axes[1].set_xlabel("Environment steps"); axes[1].set_ylabel("Success rate"); axes[1].set_ylim(-0.02, 1.05)
    if any(results[layout].values()):
        first = next(v for v in results[layout].values() if v)
        opt = first["optimal_length"]
        axes[2].axhline(opt, color="grey", linestyle="--", linewidth=1, label=f"Optimal = {opt}")
    axes[2].set_title("Greedy episode length"); axes[2].set_xlabel("Environment steps"); axes[2].set_ylabel("Steps to terminate")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(f"Maze {layout}", fontsize=13, y=1.02)
    fig.tight_layout()
    p = os.path.join(out_dir, f"learning_curves_{layout}.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def plot_summary_bars(results, out_dir):
    layouts = [l for l in results if all(a in results[l] and results[l][a] for a in ("qlearning", "dqn"))]
    if not layouts:
        return None
    algos = ["qlearning", "dqn"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.35
    x = np.arange(len(layouts))
    for i, algo in enumerate(algos):
        succ = [results[l][algo]["final_success"][0] for l in layouts]
        succ_lo = [results[l][algo]["final_success"][1] for l in layouts]
        succ_hi = [results[l][algo]["final_success"][2] for l in layouts]
        succ_err = [[s - lo for s, lo in zip(succ, succ_lo)],
                    [hi - s for s, hi in zip(succ, succ_hi)]]
        wt = [results[l][algo]["wall_time"][0] for l in layouts]
        wt_lo = [results[l][algo]["wall_time"][1] for l in layouts]
        wt_hi = [results[l][algo]["wall_time"][2] for l in layouts]
        wt_err = [[v - lo for v, lo in zip(wt, wt_lo)],
                  [hi - v for v, hi in zip(wt, wt_hi)]]
        axes[0].bar(x + (i - 0.5) * width, succ, width, yerr=succ_err,
                    capsize=4, label=ALGO_LABELS[algo], color=ALGO_COLORS[algo])
        axes[1].bar(x + (i - 0.5) * width, wt, width, yerr=wt_err,
                    capsize=4, label=ALGO_LABELS[algo], color=ALGO_COLORS[algo])
    axes[0].set_xticks(x); axes[0].set_xticklabels(layouts, rotation=10)
    axes[0].set_ylabel("Final greedy success rate"); axes[0].set_ylim(0, 1.05); axes[0].set_title("Final policy quality (mean and 95% bootstrap CI)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(layouts, rotation=10)
    axes[1].set_ylabel("Wall-clock training time (s)"); axes[1].set_title("Compute cost (mean and 95% bootstrap CI)")
    for ax in axes:
        ax.grid(alpha=0.3, axis="y"); ax.legend()
    fig.tight_layout()
    p = os.path.join(out_dir, "summary_bars.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def write_summary_csv(results, path):
    rows = ["layout,algorithm,n_seeds,final_success_mean,final_success_lo95,final_success_hi95,"
            "step_to_95_mean,step_to_95_lo95,step_to_95_hi95,"
            "auc_mean,auc_lo95,auc_hi95,"
            "wall_mean,wall_lo95,wall_hi95,optimal_length"]
    for layout, by_algo in results.items():
        for algo, agg in by_algo.items():
            if not agg:
                continue
            rows.append(",".join(str(x) for x in [
                layout, algo, agg["n_seeds"],
                f"{agg['final_success'][0]:.4f}", f"{agg['final_success'][1]:.4f}", f"{agg['final_success'][2]:.4f}",
                f"{agg['step_to_95pct'][0]:.1f}", f"{agg['step_to_95pct'][1]:.1f}", f"{agg['step_to_95pct'][2]:.1f}",
                f"{agg['auc_success'][0]:.3f}", f"{agg['auc_success'][1]:.3f}", f"{agg['auc_success'][2]:.3f}",
                f"{agg['wall_time'][0]:.3f}", f"{agg['wall_time'][1]:.3f}", f"{agg['wall_time'][2]:.3f}",
                agg['optimal_length'],
            ]))
    with open(path, "w") as f:
        f.write("\n".join(rows))


def write_welch_csv(rows, path):
    out = ["layout,metric,n_ql,n_dqn,t,df,p,mean_diff,cohen_d"]
    for r in rows:
        out.append(",".join(str(x) for x in [
            r["layout"], r["metric"], r["n_ql"], r["n_dqn"],
            f"{r['t']:.3f}", f"{r['df']:.2f}", f"{r['p']:.4g}",
            f"{r['mean_diff']:.4f}", f"{r['cohen_d']:.3f}",
        ]))
    with open(path, "w") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--layouts", nargs="*", default=None)
    parser.add_argument("--algos", nargs="*", default=["qlearning", "dqn"])
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--aggregate", action="store_true",
                        help="Skip running and just (re)build summaries from raw/")
    args = parser.parse_args()

    layouts = args.layouts or list(LAYOUT_BUDGETS.keys())
    seeds = args.seeds if args.seeds is not None else SEEDS
    budgets = {l: dict(LAYOUT_BUDGETS[l]) for l in layouts}
    if args.quick:
        seeds = [0, 1]
        for l in budgets:
            budgets[l]["total_steps"] //= 5
            budgets[l]["eval_every"] = max(200, budgets[l]["eval_every"] // 5)

    if not args.aggregate:
        run_chunk(layouts, args.algos, seeds, budgets, tag="main")

    # Aggregate from raw/
    full_layouts = list(LAYOUT_BUDGETS.keys())
    full_algos = ["qlearning", "dqn", "double_dqn", "linear_q", "coord_dqn"]
    results = aggregate_all(full_layouts, full_algos, tag="main")
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_summary_csv(results, os.path.join(args.results_dir, "summary.csv"))
    welch = welch_table(full_layouts, tag="main")
    write_welch_csv(welch, os.path.join(args.results_dir, "welch.csv"))
    for layout in full_layouts:
        if any(results[layout].values()):
            plot_layout(layout, results, args.results_dir)
    plot_summary_bars(results, args.results_dir)
    print("Aggregated and wrote summaries.", flush=True)


if __name__ == "__main__":
    main()
