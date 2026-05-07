"""Tabular Q-Learning agent (Watkins, 1989).

Implements off-policy temporal-difference control with the canonical update::

    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') * (1 - done) - Q(s, a)]

with epsilon-greedy exploration and a linear epsilon schedule.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class QLearningConfig:
    alpha: float = 0.5            # learning rate
    gamma: float = 0.99           # discount factor
    eps_start: float = 1.0        # initial exploration rate
    eps_end: float = 0.05         # final exploration rate
    eps_decay_steps: int = 5000   # linear decay horizon (env steps)
    optimistic_init: float = 0.0  # value used to initialise Q(s,a)


class QLearningAgent:
    """Vanilla tabular Q-learning over a discrete (S x A) Q-table."""

    def __init__(self, n_states: int, n_actions: int, cfg: QLearningConfig, seed: int = 0):
        self.n_states = n_states
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.Q = np.full((n_states, n_actions), cfg.optimistic_init, dtype=np.float64)
        self.steps = 0

    # --------------------------------------------------------------- policy
    def epsilon(self) -> float:
        cfg = self.cfg
        frac = min(1.0, self.steps / max(1, cfg.eps_decay_steps))
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    def act(self, state: int, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        # Tie-break randomly among argmax actions for stability
        q = self.Q[state]
        max_q = q.max()
        candidates = np.flatnonzero(q == max_q)
        return int(self.rng.choice(candidates))

    # -------------------------------------------------------------- learning
    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> float:
        target = r + (0.0 if done else self.cfg.gamma * self.Q[s_next].max())
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.cfg.alpha * td_error
        self.steps += 1
        return float(td_error)
