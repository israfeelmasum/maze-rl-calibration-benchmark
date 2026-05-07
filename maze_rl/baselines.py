"""Additional value-based baselines requested by the calibration review.

Three thin variants of the DQN code path that isolate specific design
choices, so the headline Q-Learning vs. DQN gap can be attributed to a
single mechanism rather than the entire stack.

* :class:`LinearQAgent` -- one-hot DQN with **no hidden layer**. The
  underlying parameter matrix is mathematically equivalent to a Q-table
  updated by Adam on a clipped Bellman residual instead of by the
  classical TD step. Isolates "depth" from "function approximation".

* :class:`DoubleDQNAgent` -- standard DQN with the **Double DQN target**
  of van Hasselt, Guez and Silver (2016): action selection uses the
  online network, evaluation uses the target network. Isolates the
  effect of overestimation bias.

* :class:`CoordDQNAgent` -- DQN that observes a normalised (row, col)
  pair instead of a one-hot state index. The per-cell linear collapse
  vanishes; the network must learn a smooth value surface over a 2-D
  input. Isolates "spatial generalisation".

All three reuse the :class:`MLP`, :class:`Adam`, and
:class:`ReplayBuffer` utilities from :mod:`maze_rl.dqn` and the same
training loop in :mod:`maze_rl.train`.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

from .dqn import MLP, Adam, ReplayBuffer, DQNConfig, DQNAgent


# ---------------------------------------------------------------------------
# Linear Q-network: one-hot input -> linear -> n_actions
# ---------------------------------------------------------------------------

class LinearQNet:
    """Single-matrix model. ``forward(x)`` returns ``x @ W + b``.

    Behaviour is identical to a tabular Q-table when ``x`` is one-hot,
    so this baseline isolates the *optimiser* (Adam + replay + target
    network) from the *function approximator depth*.
    """

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator,
                 init_b: float = 0.0):
        self.W = rng.standard_normal((in_dim, out_dim)).astype(np.float32) * 0.01
        self.b = np.full(out_dim, init_b, dtype=np.float32)

    def params(self):
        return [self.W, self.b]

    def copy_from(self, other: "LinearQNet") -> None:
        self.W = other.W.copy()
        self.b = other.b.copy()

    def forward(self, x: np.ndarray):
        return x @ self.W + self.b, (x,)

    def backward(self, dout: np.ndarray, cache):
        (x,) = cache
        gW = x.T @ dout
        gb = dout.sum(axis=0)
        return [gW, gb]


class LinearQAgent(DQNAgent):
    """One-hot DQN with no hidden layer. Same training loop as DQN."""

    def __init__(self, n_states: int, n_actions: int, cfg: DQNConfig,
                 seed: int = 0):
        # Skip DQNAgent.__init__'s MLP construction; build linear nets instead.
        self.n_states = n_states
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.online = LinearQNet(n_states, n_actions, self.rng,
                                 init_b=cfg.optimistic_init)
        self.target = LinearQNet(n_states, n_actions, self.rng,
                                 init_b=cfg.optimistic_init)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, n_states, self.rng)
        self.steps = 0
        self._I = np.eye(n_states, dtype=np.float32)


# ---------------------------------------------------------------------------
# Double DQN: action selected by online, evaluated by target
# ---------------------------------------------------------------------------

class DoubleDQNAgent(DQNAgent):
    """Mnih et al. 2015 architecture with van Hasselt 2016 target."""

    def _train_step(self) -> Optional[float]:
        if self.buffer.size < self.cfg.batch_size:
            return None
        s, a, r, s_next, done = self.buffer.sample(self.cfg.batch_size)
        # Double DQN target: argmax via online, evaluate via target
        q_next_online, _ = self.online.forward(s_next)
        a_next = q_next_online.argmax(axis=1)
        q_next_target, _ = self.target.forward(s_next)
        max_q_next = q_next_target[np.arange(self.cfg.batch_size), a_next]
        target = r + (1.0 - done) * self.cfg.gamma * max_q_next
        # Predicted Q for chosen actions
        q_pred, cache = self.online.forward(s)
        q_taken = q_pred[np.arange(self.cfg.batch_size), a]
        td_error = q_taken - target
        td_error = np.clip(td_error, -self.cfg.grad_clip, self.cfg.grad_clip)
        dQ = np.zeros_like(q_pred)
        dQ[np.arange(self.cfg.batch_size), a] = td_error / self.cfg.batch_size
        grads = self.online.backward(dQ, cache)
        self.opt.step(self.online.params(), grads)
        return float((td_error ** 2).mean())


# ---------------------------------------------------------------------------
# Coordinate-input DQN: 2-D normalised (row, col) instead of one-hot
# ---------------------------------------------------------------------------

class CoordDQNAgent(DQNAgent):
    """DQN whose state representation is the agent's normalised (row, col).

    Network input dimension is 2 instead of ``n_states``. The replay
    buffer stores 2-D coordinates rather than one-hot rows, so memory
    usage is independent of grid size.
    """

    def __init__(self, height: int, width: int, n_actions: int,
                 cfg: DQNConfig, seed: int = 0):
        self.height = int(height)
        self.width = int(width)
        self.n_states = height * width  # for compatibility with experiments
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        in_dim = 2
        self.online = MLP(in_dim, cfg.hidden, n_actions, self.rng)
        if cfg.optimistic_init != 0.0:
            self.online.b2[:] = cfg.optimistic_init
        self.target = MLP(in_dim, cfg.hidden, n_actions, self.rng)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, in_dim, self.rng)
        self.steps = 0
        # Pre-compute the coordinate vector for every state index
        idx = np.arange(self.n_states)
        rows = (idx // self.width).astype(np.float32) / max(self.height - 1, 1)
        cols = (idx % self.width).astype(np.float32) / max(self.width - 1, 1)
        self._coords = np.stack([rows, cols], axis=1)  # (n_states, 2)

    def _onehot(self, s_idx: int) -> np.ndarray:
        """Override: returns the 2-D coordinate vector instead of one-hot."""
        return self._coords[s_idx].copy()

    def act(self, state: int, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        x = self._coords[state][None, :]
        q, _ = self.online.forward(x)
        max_q = q[0].max()
        cand = np.flatnonzero(q[0] == max_q)
        return int(self.rng.choice(cand))


def parameter_count(agent) -> int:
    """Total scalar parameters in the online network. Used for the compute
    table in the paper (alongside wall-clock and gradient-step counts)."""
    if hasattr(agent, "online"):
        return sum(p.size for p in agent.online.params())
    if hasattr(agent, "Q"):
        return int(agent.Q.size)
    return 0
