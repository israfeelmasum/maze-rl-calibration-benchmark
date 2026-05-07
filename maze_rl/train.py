"""Generic training loop that works with any agent exposing
``act(state)`` and ``update(s, a, r, s_next, done)``.

The loop returns per-episode metrics (return, length, success flag) and
a periodic *greedy* evaluation curve, which is what we plot in the paper.
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import List

from .env import MazeEnv


@dataclass
class TrainResult:
    returns: List[float] = field(default_factory=list)
    lengths: List[int] = field(default_factory=list)
    successes: List[int] = field(default_factory=list)   # 1 if reached goal
    eval_steps: List[int] = field(default_factory=list)  # env step at eval
    eval_returns: List[float] = field(default_factory=list)
    eval_success_rate: List[float] = field(default_factory=list)
    eval_lengths: List[float] = field(default_factory=list)
    wall_time_s: float = 0.0
    total_env_steps: int = 0


def evaluate(env_factory, agent, episodes: int = 20) -> tuple[float, float, float]:
    """Greedy roll-outs. Returns (mean_return, success_rate, mean_length)."""
    rets, succ, lens = [], [], []
    for ep in range(episodes):
        env = env_factory(seed=10_000 + ep)
        s = env.reset(seed=10_000 + ep)
        done = False
        ret = 0.0
        steps = 0
        while not done:
            a = agent.act(s, greedy=True)
            r = env.step(a)
            ret += r.reward
            steps += 1
            s = r.obs
            done = r.terminated or r.truncated
        rets.append(ret)
        succ.append(1 if r.terminated and r.reward > 0 else 0)
        lens.append(steps)
    return float(np.mean(rets)), float(np.mean(succ)), float(np.mean(lens))


def train(
    env_factory,
    agent,
    total_steps: int = 30_000,
    eval_every: int = 1_000,
    eval_episodes: int = 20,
    log_every: int = 5_000,
    verbose: bool = False,
) -> TrainResult:
    """Run ``total_steps`` env interactions and periodically evaluate."""
    res = TrainResult()
    t0 = time.time()
    env: MazeEnv = env_factory()
    s = env.reset()
    ep_ret, ep_len = 0.0, 0
    success = 0

    while res.total_env_steps < total_steps:
        a = agent.act(s)
        out = env.step(a)
        done = out.terminated or out.truncated
        agent.update(s, a, out.reward, out.obs, out.terminated)
        ep_ret += out.reward
        ep_len += 1
        s = out.obs
        res.total_env_steps += 1

        if done:
            success = 1 if out.terminated and out.reward > 0 else 0
            res.returns.append(ep_ret)
            res.lengths.append(ep_len)
            res.successes.append(success)
            env = env_factory()
            s = env.reset()
            ep_ret, ep_len = 0.0, 0

        if res.total_env_steps % eval_every == 0:
            er, sr, el = evaluate(env_factory, agent, eval_episodes)
            res.eval_steps.append(res.total_env_steps)
            res.eval_returns.append(er)
            res.eval_success_rate.append(sr)
            res.eval_lengths.append(el)
            if verbose and res.total_env_steps % log_every == 0:
                print(
                    f"[step {res.total_env_steps:>6}] "
                    f"eval return {er:+.3f} | success {sr*100:5.1f}% | len {el:5.1f} "
                    f"| eps {getattr(agent, 'epsilon', lambda: float('nan'))():.3f}"
                )

    res.wall_time_s = time.time() - t0
    return res
