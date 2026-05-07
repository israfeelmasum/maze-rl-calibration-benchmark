"""Slip-probability sweep on medium_8x8.

Tests whether the tabular advantage survives stochastic dynamics. Each
slip value runs both Q-Learning and DQN with `--n_seeds` (default 5)
seeds. Idempotent: cached raw runs under ``results/raw/slip_*`` are
reused.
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

LAYOUT = "medium_8x8"
SLIPS = [0.0, 0.05, 0.10, 0.20]
ALGOS = ["qlearning", "dqn"]


def tag_for(slip: float) -> str:
    return f"slip_{slip:g}".replace(".", "p")


def run_chunk(slips, algos, seeds):
    os.makedirs(RAW_DIR, exist_ok=True)
    budget = LAYOUT_BUDGETS[LAYOUT]
    t0 = time.time()
    n_done = n_skip = 0
    for slip in slips:
        for algo in algos:
            for seed in seeds:
                tag = tag_for(slip)
                p = raw_path(LAYOUT, algo, seed, tag)
                if os.path.exists(p):
                    n_skip += 1
                    continue
                print(f"[{tag}] {algo:10s} seed={seed} slip={slip}", flush=True)
                r = run_one(algo, LAYOUT, seed, budget, slip=slip)
                with open(p, "w") as f:
                    json.dump(r, f)
                n_done += 1
    print(f"chunk done: {n_done} new, {n_skip} skipped, {time.time()-t0:.1f}s",
          flush=True)


def aggregate(slips, algos, seeds):
    rows = []
    summary = []
    for slip in slips:
        for algo in algos:
            tag = tag_for(slip)
            runs = []
            for seed in seeds:
                p = raw_path(LAYOUT, algo, seed, tag)
                if os.path.exists(p):
                    runs.append(json.load(open(p)))
            if not runs:
                continue
            row = {
                "slip": slip, "algo": algo, "n": len(runs),
                "final_success": [r["final_success_rate"] for r in runs],
                "step_to_95":   [r["step_to_95pct_success"] for r in runs],
                "auc":          [r["auc_success"]   for r in runs],
                "wall":         [r["wall_time_s"]   for r in runs],
                "final_length": [r["final_length"]  for r in runs],
            }
            rows.append(row)
            summary.append({
                "slip": slip, "algo": algo, "n": len(runs),
                "final_success": bootstrap_ci(row["final_success"]),
                "step_to_95":   bootstrap_ci(row["step_to_95"]),
                "auc":          bootstrap_ci(row["auc"]),
                "wall":         bootstrap_ci(row["wall"]),
            })
    return rows, summary


def write_csv(summary, path):
    out = ["slip,algorithm,n_seeds,final_success_mean,final_success_lo95,"
           "final_success_hi95,step_to_95_mean,step_to_95_lo95,step_to_95_hi95,"
           "auc_mean,auc_lo95,auc_hi95"]
    for s in summary:
        out.append(",".join(str(x) for x in [
            s["slip"], s["algo"], s["n"],
            f"{s['final_success'][0]:.4f}", f"{s['final_success'][1]:.4f}",
            f"{s['final_success'][2]:.4f}",
            f"{s['step_to_95'][0]:.1f}", f"{s['step_to_95'][1]:.1f}",
            f"{s['step_to_95'][2]:.1f}",
            f"{s['auc'][0]:.3f}", f"{s['auc'][1]:.3f}", f"{s['auc'][2]:.3f}",
        ]))
    with open(path, "w") as f:
        f.write("\n".join(out))


def plot(rows, out_path):
    if not rows:
        return None
    by_algo = {a: [r for r in rows if r["algo"] == a] for a in ALGOS}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    color = {"qlearning": "#1f77b4", "dqn": "#d62728"}
    label = {"qlearning": "Q-Learning", "dqn": "DQN"}
    rng_jitter = np.random.default_rng(0)
    for algo in ALGOS:
        runs = by_algo[algo]
        if not runs:
            continue
        # Per-seed scatter, slight x-jitter per algo to avoid overprint
        algo_offset = -0.005 if algo == "qlearning" else 0.005
        for r in runs:
            jx = rng_jitter.normal(0, 0.003, size=len(r["final_success"]))
            axes[0].scatter([r["slip"] + algo_offset + j for j in jx],
                            r["final_success"], color=color[algo],
                            alpha=0.35, s=20, zorder=2)
            jx = rng_jitter.normal(0, 0.003, size=len(r["step_to_95"]))
            ys = [v if v >= 0 else np.nan for v in r["step_to_95"]]
            axes[1].scatter([r["slip"] + algo_offset + j for j in jx], ys,
                            color=color[algo], alpha=0.35, s=20, zorder=2)
        xs = [r["slip"] for r in runs]
        succ_ci = [bootstrap_ci(r["final_success"]) for r in runs]
        s95_ci  = [bootstrap_ci(r["step_to_95"])    for r in runs]
        succ_m = [c[0] for c in succ_ci]
        succ_lo = [m - c[1] for m, c in zip(succ_m, succ_ci)]
        succ_hi = [c[2] - m for m, c in zip(succ_m, succ_ci)]
        axes[0].errorbar(xs, succ_m, yerr=[succ_lo, succ_hi], capsize=4,
                         marker="o", linewidth=2, color=color[algo],
                         label=label[algo], zorder=3)
        s95_m = [c[0] for c in s95_ci]
        s95_lo = [m - c[1] for m, c in zip(s95_m, s95_ci)]
        s95_hi = [c[2] - m for m, c in zip(s95_m, s95_ci)]
        axes[1].errorbar(xs, s95_m, yerr=[s95_lo, s95_hi], capsize=4,
                         marker="o", linewidth=2, color=color[algo],
                         label=label[algo], zorder=3)
    axes[0].set_xlabel("Slip probability")
    axes[0].set_ylabel("Final greedy success rate")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("Robustness to stochastic transitions")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Slip probability")
    axes[1].set_ylabel("Steps to 95% greedy success")
    axes[1].set_title("Sample efficiency vs. slip")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle(f"Slip-probability sweep on {LAYOUT}", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(5)))
    parser.add_argument("--slips", nargs="*", type=float, default=SLIPS)
    parser.add_argument("--algos", nargs="*", default=ALGOS)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if not args.aggregate:
        run_chunk(args.slips, args.algos, args.seeds)
    full_seeds = list(range(10))
    rows, summary = aggregate(SLIPS, ALGOS, full_seeds)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_csv(summary, os.path.join(RESULTS_DIR, "sweep_slip.csv"))
    plot(rows, os.path.join(RESULTS_DIR, "sweep_slip.png"))
    print("Slip sweep aggregated.", flush=True)


if __name__ == "__main__":
    main()
