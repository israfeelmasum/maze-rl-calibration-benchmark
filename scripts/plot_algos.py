"""Render the algorithmic-ablation summary figure used in §6.6.

Loads the per-algo aggregates from ``results/metrics.json`` and produces
a two-panel plot: final greedy success rate and steps-to-95% for each
algorithm, grouped by maze. Bars are mean across 10 seeds with 95%
bootstrap confidence intervals as error bars.
"""

from __future__ import annotations

import json
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

ALGOS = ["qlearning", "dqn", "double_dqn", "linear_q", "coord_dqn"]
LABELS = {
    "qlearning":  "Q-Learning",
    "dqn":        "DQN",
    "double_dqn": "Double DQN",
    "linear_q":   "Linear Q",
    "coord_dqn":  "Coord DQN",
}
COLORS = {
    "qlearning":  "#1f77b4",
    "dqn":        "#d62728",
    "double_dqn": "#ff7f0e",
    "linear_q":   "#2ca02c",
    "coord_dqn":  "#9467bd",
}
LAYOUTS = ["small_5x5", "medium_8x8", "large_10x10_traps"]


def main():
    m = json.load(open(os.path.join(RESULTS, "metrics.json")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = 0.16
    x = np.arange(len(LAYOUTS))

    for i, algo in enumerate(ALGOS):
        succ_m, succ_lo, succ_hi = [], [], []
        s95_m, s95_lo, s95_hi = [], [], []
        for l in LAYOUTS:
            agg = m[l].get(algo, {})
            if agg:
                fs = agg["final_success"]
                s95 = agg["step_to_95pct"]
                succ_m.append(fs[0]); succ_lo.append(fs[0] - fs[1]); succ_hi.append(fs[2] - fs[0])
                s95_m.append(max(0, s95[0]))
                s95_lo.append(max(0, s95[0] - s95[1]))
                s95_hi.append(max(0, s95[2] - s95[0]))
            else:
                succ_m.append(0); succ_lo.append(0); succ_hi.append(0)
                s95_m.append(0); s95_lo.append(0); s95_hi.append(0)
        offset = (i - 2) * width
        axes[0].bar(x + offset, succ_m, width, yerr=[succ_lo, succ_hi],
                    capsize=3, label=LABELS[algo], color=COLORS[algo])
        axes[1].bar(x + offset, s95_m, width, yerr=[s95_lo, s95_hi],
                    capsize=3, label=LABELS[algo], color=COLORS[algo])

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(LAYOUTS, rotation=10)
    axes[0].set_ylabel("Final greedy success rate")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Final policy quality")
    axes[0].legend(fontsize=9, ncol=3)
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LAYOUTS, rotation=10)
    axes[1].set_ylabel("Steps to 95% greedy success")
    axes[1].set_title("Sample efficiency (lower is better)")
    axes[1].legend(fontsize=9, ncol=3)
    axes[1].grid(alpha=0.3, axis="y")

    fig.suptitle("Algorithmic ablation across mazes (mean and 95% bootstrap CI, n=10)",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    out = os.path.join(RESULTS, "algos_summary.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
