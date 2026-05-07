"""Deep Q-Network agent implemented from scratch in NumPy.

We deliberately avoid third-party deep-learning frameworks so the entire
training pipeline -- forward pass, backprop, optimiser, replay buffer,
target network -- is auditable in a single file. The architecture is a
two-layer ReLU MLP that maps a one-hot encoding of the state to Q-values
over the four discrete actions.

Implementation faithfully follows Mnih et al. (2015) at small scale:

* Experience replay with uniform sampling (Lin, 1992).
* Periodically synchronised target network for the Bellman targets.
* Huber-style loss is approximated by gradient clipping at 1.0.
* Adam optimiser (Kingma & Ba, 2015).
"""

from __future__ import annotations

import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Tiny NumPy MLP
# ---------------------------------------------------------------------------

class MLP:
    """Two-layer fully connected network with ReLU activation."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator):
        # He initialisation
        self.W1 = rng.standard_normal((in_dim, hidden)).astype(np.float32) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = rng.standard_normal((hidden, out_dim)).astype(np.float32) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def copy_from(self, other: "MLP") -> None:
        self.W1 = other.W1.copy()
        self.b1 = other.b1.copy()
        self.W2 = other.W2.copy()
        self.b2 = other.b2.copy()

    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0.0)
        out = h1 @ self.W2 + self.b2
        cache = (x, z1, h1)
        return out, cache

    def backward(self, dout: np.ndarray, cache):
        x, z1, h1 = cache
        gW2 = h1.T @ dout
        gb2 = dout.sum(axis=0)
        dh1 = dout @ self.W2.T
        dz1 = dh1 * (z1 > 0)
        gW1 = x.T @ dz1
        gb1 = dz1.sum(axis=0)
        return [gW1, gb1, gW2, gb2]


class Adam:
    """Standard Adam optimiser with bias correction."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class ReplayBuffer:
    """Fixed-size uniform replay buffer of (s, a, r, s', done) tuples."""

    def __init__(self, capacity: int, state_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s_next = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def push(self, s, a, r, s_next, done):
        i = self.idx
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s_next[i] = s_next
        self.done[i] = float(done)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.s_next[idx], self.done[idx]


# ---------------------------------------------------------------------------
# DQN agent
# ---------------------------------------------------------------------------

@dataclass
class DQNConfig:
    hidden: int = 64
    lr: float = 5e-4
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 5000
    batch_size: int = 64
    buffer_size: int = 20000
    warmup_steps: int = 500       # collect random transitions before learning
    train_freq: int = 1           # gradient step every K env steps
    target_sync: int = 200        # hard-copy target net every K env steps
    grad_clip: float = 1.0
    optimistic_init: float = 0.0  # output bias ``b2``; mirrors Q-Learning's
                                  # optimistic-init trick to drive exploration
                                  # in sparse-reward grid-worlds.


class DQNAgent:
    """One-hot state DQN with target network and uniform replay."""

    def __init__(self, n_states: int, n_actions: int, cfg: DQNConfig, seed: int = 0):
        self.n_states = n_states
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.online = MLP(n_states, cfg.hidden, n_actions, self.rng)
        if cfg.optimistic_init != 0.0:
            self.online.b2[:] = cfg.optimistic_init
        self.target = MLP(n_states, cfg.hidden, n_actions, self.rng)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, n_states, self.rng)
        self.steps = 0
        # Pre-computed identity matrix for fast one-hot lookup
        self._I = np.eye(n_states, dtype=np.float32)

    def epsilon(self) -> float:
        cfg = self.cfg
        frac = min(1.0, self.steps / max(1, cfg.eps_decay_steps))
        return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)

    def _onehot(self, s_idx: int) -> np.ndarray:
        # Row of the cached identity matrix; copy because the buffer stores it.
        return self._I[s_idx].copy()

    def act(self, state: int, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        x = self._I[state][None, :]
        q, _ = self.online.forward(x)
        max_q = q[0].max()
        cand = np.flatnonzero(q[0] == max_q)
        return int(self.rng.choice(cand))

    def store(self, s: int, a: int, r: float, s_next: int, done: bool):
        self.buffer.push(self._onehot(s), a, r, self._onehot(s_next), done)

    def _train_step(self) -> Optional[float]:
        if self.buffer.size < self.cfg.batch_size:
            return None
        s, a, r, s_next, done = self.buffer.sample(self.cfg.batch_size)
        # Bellman target using target network
        q_next, _ = self.target.forward(s_next)
        max_q_next = q_next.max(axis=1)
        target = r + (1.0 - done) * self.cfg.gamma * max_q_next
        # Predicted Q for chosen actions
        q_pred, cache = self.online.forward(s)
        q_taken = q_pred[np.arange(self.cfg.batch_size), a]
        # Gradient of MSE on the taken-action slot only
        td_error = q_taken - target  # (B,)
        # Gradient clip per-sample (Huber-ish)
        td_error = np.clip(td_error, -self.cfg.grad_clip, self.cfg.grad_clip)
        dQ = np.zeros_like(q_pred)
        dQ[np.arange(self.cfg.batch_size), a] = td_error / self.cfg.batch_size
        grads = self.online.backward(dQ, cache)
        self.opt.step(self.online.params(), grads)
        return float((td_error ** 2).mean())

    def update(self, s: int, a: int, r: float, s_next: int, done: bool):
        self.store(s, a, r, s_next, done)
        self.steps += 1
        loss = None
        if self.steps >= self.cfg.warmup_steps and self.steps % self.cfg.train_freq == 0:
            loss = self._train_step()
        if self.steps % self.cfg.target_sync == 0:
            self.target.copy_from(self.online)
        return loss
        return float((td_error ** 2).mean())

    def update(self, s: int, a: int, r: float, s_next: int, done: bool):
        self.store(s, a, r, s_next, done)
        self.steps += 1
        loss = None
        if self.steps >= self.cfg.warmup_steps and self.steps % self.cfg.train_freq == 0:
            loss = self._train_step()
        if self.steps % self.cfg.target_sync == 0:
            self.target.copy_from(self.online)
        return loss
