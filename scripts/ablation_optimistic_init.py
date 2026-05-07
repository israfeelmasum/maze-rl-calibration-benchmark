"""Optimistic-init ablation on the large_10x10_traps maze.

Sweeps DQN's ``optimistic_init`` ∈ {0.0, 0.1, 0.2, 0.5, 1.0} and runs
``--n_seeds`` (default 5) seeds per value. Idempotent: cached raw runs
under ``results/raw/optinit__*`` are reused. Aggregation produces a CSV
and a single ablation figure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments import (run_one, raw_path, RAW_DIR, RESULTS_DIR,
                         LAYOUT_BUDGETS)
from maze_rl.stats import bootstrap_ci

LAYOUT = "large_10x10_traps"
INIT_VALUES = [0.0, 0.1, 0.2, 0.5, 1.0]


def tag_for(v: float) -> str:
    return f"optinit_{v:g}".replace(".", "p")


def run_chunk(values, seeds):
    os.makedirs(RAW_DIR, exist_ok=True)
    budget = LAYOUT_BUDGETS[LAYOUT]
    t0 = time.time()
    n_done = n_skip = 0
    for v in values:
        tag = tag_for(v)
        for seed in seeds:
            p = raw_path(LAYOUT, "dqn", seed, tag)
            if os.path.exists(p):
                n_skip += 1
                continue
            print(f"[{tag}] dqn seed={seed} optimistic_init={v}", flush=True)
            r = run_one("dqn", LAYOUT, seed, budget,
                        dqn_overrides={"optimistic_init": v})
            with open(p, "w") as f:
                json.dump(r, f)
            n_done += 1
    print(f"chunk done: {n_done} new, {n_skip} skipped, "
          f"{time.time()-t0:.1f}s", flush=True)


def aggregate(values, seeds):
    rows = []
    summary = []
    for v in values:
        tag = tag_for(v)
        runs = []
        for seed in seeds:
            p = raw_path(LAYOUT, "dqn", seed, tag)
            if os.path.exists(p):
                runs.append(json.load(open(p)))
        if not runs:
            continue
        rows.append({
            "optimistic_init": v,
            "n": len(runs),
            "final_success": [r["final_success_rate"] for r in runs],
            "step_to_95":   [r["step_to_95pct_success"] for r in runs],
            "auc":          [r["auc_success"]   for r in runs],
            "wall":         [r["wall_time_s"]   for r in runs],
        })
        succ_ci = bootstrap_ci(rows[-1]["final_success"])
        s95_ci  = bootstrap_ci(rows[-1]["step_to_95"])
        summary.append({"optimistic_init": v, "n": len(runs),
                        "final_success": succ_ci, "step_to_95": s95_ci})
    return rows, summary


def write_csv(summary, path):
    out = ["optimistic_init,n_seeds,final_success_mean,final_success_lo95,"
           "final_success_hi95,step_to_95_mean,step_to_95_lo95,step_to_95_hi95"]
    for s in summary:
        out.append(",".join(str(x) for x in [
            s["optimistic_init"], s["n"],
            f"{s['final_success'][0]:.4f}", f"{s['final_success'][1]:.4f}",
            f"{s['final_success'][2]:.4f}",
            f"{s['step_to_95'][0]:.1f}", f"{s['step_to_95'][1]:.1f}",
            f"{s['step_to_95'][2]:.1f}",
        ]))
    with open(path, "w") as f:
        f.write("\n".join(out))


def plot(rows, out_path):
    if not rows:
        return None
    xs = [r["optimistic_init"] for r in rows]
    succ_pts = [bootstrap_ci(r["final_success"]) for r in rows]
    s95_pts  = [bootstrap_ci(r["step_to_95"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    succ_m  = [p[0] for p in succ_pts]
    succ_lo = [m - p[1] for m, p in zip(succ_m, succ_pts)]
    succ_hi = [p[2] - m for m, p in zip(succ_m, succ_pts)]
    # Per-seed scatter overlay
    rng_jitter = np.random.default_rng(0)
    for r in rows:
        jitter = rng_jitter.normal(0, 0.012, size=len(r["final_success"]))
        axes[0].scatter([r["optimistic_init"] + j for j in jitter],
                        r["final_success"], color="#d62728",
                        alpha=0.35, s=22, zorder=2)
    axes[0].errorbar(xs, succ_m, yerr=[succ_lo, succ_hi], capsize=4,
                     marker="o", color="#d62728", linewidth=2, zorder=3)
    axes[0].set_xlabel("Optimistic output bias (b₂)")
    axes[0].set_ylabel("Final greedy success rate")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("Effect of optimistic initialisation")
    axes[0].grid(alpha=0.3)

    s95_m  = [p[0] for p in s95_pts]
    s95_lo = [m - p[1] for m, p in zip(s95_m, s95_pts)]
    s95_hi = [p[2] - m for m, p in zip(s95_m, s95_pts)]
    # Convert -1 (never reached) to NaN for plotting clarity
    s95_plot = [np.nan if m < 0 else m for m in s95_m]
    for r in rows:
        jitter = rng_jitter.normal(0, 0.012, size=len(r["step_to_95"]))
        # plot only successful seeds (>= 0)
        ys = [v if v >= 0 else np.nan for v in r["step_to_95"]]
        axes[1].scatter([r["optimistic_init"] + j for j in jitter], ys,
                        color="#d62728", alpha=0.35, s=22, zorder=2)
    axes[1].errorbar(xs, s95_plot, yerr=[s95_lo, s95_hi], capsize=4,
                     marker="o", color="#d62728", linewidth=2, zorder=3)
    axes[1].set_xlabel("Optimistic output bias (b₂)")
    axes[1].set_ylabel("Steps to 95% greedy success")
    axes[1].set_title("Sample efficiency (lower is better)")
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"DQN optimistic-init ablation on {LAYOUT}", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(5)))
    parser.add_argument("--values", nargs="*", type=float, default=INIT_VALUES)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if not args.aggregate:
        run_chunk(args.values, args.seeds)

    full_seeds = list(range(10))
    rows, summary = aggregate(INIT_VALUES, full_seeds)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_csv(summary, os.path.join(RESULTS_DIR, "ablation_optimistic_init.csv"))
    plot(rows, os.path.join(RESULTS_DIR, "ablation_optimistic_init.png"))
    print("Optimistic-init ablation aggregation written.", flush=True)


if __name__ == "__main__":
    main()
