"""Grid-world maze environment.

The MazeEnv is a discrete-state, discrete-action MDP. The agent occupies a
cell on an HxW grid and must reach a goal cell while avoiding walls and
(optional) traps. Observations are returned both as the integer state index
(used by tabular Q-Learning) and as a one-hot vector (used by DQN). This
dual interface lets us compare algorithms on identical dynamics.

Coordinate convention
---------------------
Position is stored as ``(row, col)`` with ``row`` increasing downward.
The four primitive actions are::

    0 = UP    (row - 1)
    1 = RIGHT (col + 1)
    2 = DOWN  (row + 1)
    3 = LEFT  (col - 1)

Reward shaping
--------------
* ``+1`` on entering the goal cell (terminal),
* ``-1`` on stepping into a trap (terminal in default config),
* a small per-step cost (``step_penalty``) to encourage shortest paths,
* ``0`` for a wall bump (the agent stays put and incurs ``step_penalty``).

The dynamics are deterministic by default. Setting ``slip_prob > 0``
introduces stochasticity: with probability ``slip_prob`` the executed
action is replaced by a uniformly random neighbour direction, mimicking
the classical FrozenLake-style slippery transitions.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

# Action constants
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_DELTAS = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}
ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]


@dataclass
class StepResult:
    """Container for ``(observation, reward, terminated, truncated, info)``."""

    obs: int
    reward: float
    terminated: bool
    truncated: bool
    info: dict


# ---------------------------------------------------------------------------
# Built-in maze layouts. ``S`` is start, ``G`` is goal, ``#`` is a wall, ``T``
# is a trap, and ``.`` is free space. Mazes are intentionally small but cover
# three difficulty regimes used in our experiments.
# ---------------------------------------------------------------------------

LAYOUTS = {
    "small_5x5": [
        "S....",
        ".###.",
        ".....",
        ".#.#.",
        "....G",
    ],
    "medium_8x8": [
        "S.......",
        ".###.##.",
        ".#...#..",
        ".#.#.##.",
        "...#....",
        ".###.#..",
        ".....#..",
        "##.....G",
    ],
    "large_10x10_traps": [
        "S.........",
        ".####.####",
        ".#...#...#",
        ".#.T.#.T.#",
        ".#.#.#.#.#",
        ".#.#...#.#",
        ".#.####..#",
        ".#......##",
        ".#####...#",
        ".........G",
    ],
}


class MazeEnv:
    """A small but expressive grid-world maze.

    Parameters
    ----------
    layout : str
        Key into :data:`LAYOUTS` or a list of equal-length strings using the
        characters ``S``, ``G``, ``#``, ``T``, ``.``.
    max_steps : int, optional
        Episode horizon. When exceeded, the episode is *truncated* rather
        than terminated, and the final transition's bootstrap target is
        kept (no terminal flag), as is standard.
    slip_prob : float, optional
        Probability of executing a uniformly random action instead of the
        commanded one. Defaults to 0 (deterministic).
    step_penalty : float, optional
        Per-step reward (typically negative) added to encourage shorter
        paths. Defaults to ``-0.01``.
    trap_terminal : bool, optional
        Whether stepping into a trap ends the episode. Default ``True``.
    seed : int, optional
        Seed for the internal RNG (used only when ``slip_prob > 0``).
    """

    def __init__(
        self,
        layout="small_5x5",
        max_steps: int = 200,
        slip_prob: float = 0.0,
        step_penalty: float = -0.01,
        trap_terminal: bool = True,
        seed: Optional[int] = None,
    ):
        if isinstance(layout, str):
            if layout not in LAYOUTS:
                raise KeyError(
                    f"Unknown layout '{layout}'. "
                    f"Available: {sorted(LAYOUTS)}"
                )
            grid_rows = LAYOUTS[layout]
            self.layout_name = layout
        else:
            grid_rows = list(layout)
            self.layout_name = "custom"

        self.height = len(grid_rows)
        self.width = len(grid_rows[0])
        if any(len(r) != self.width for r in grid_rows):
            raise ValueError("All rows in layout must have the same length")
        self.grid = np.array([[c for c in row] for row in grid_rows])

        # Locate special cells
        starts = np.argwhere(self.grid == "S")
        goals = np.argwhere(self.grid == "G")
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Layout must contain exactly one 'S' and one 'G'")
        self.start = tuple(starts[0])
        self.goal = tuple(goals[0])
        self.walls = set(map(tuple, np.argwhere(self.grid == "#").tolist()))
        self.traps = set(map(tuple, np.argwhere(self.grid == "T").tolist()))

        self.max_steps = int(max_steps)
        self.slip_prob = float(slip_prob)
        self.step_penalty = float(step_penalty)
        self.trap_terminal = bool(trap_terminal)

        self.n_states = self.height * self.width
        self.n_actions = 4

        self._rng = np.random.default_rng(seed)
        self._steps = 0
        self.agent: Tuple[int, int] = self.start

    # ------------------------------------------------------------------ utils
    def _to_idx(self, pos: Tuple[int, int]) -> int:
        return pos[0] * self.width + pos[1]

    def _in_bounds(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.height and 0 <= c < self.width

    def one_hot(self, idx: Optional[int] = None) -> np.ndarray:
        """Return a one-hot encoding of the current state (or ``idx``)."""
        if idx is None:
            idx = self._to_idx(self.agent)
        v = np.zeros(self.n_states, dtype=np.float32)
        v[idx] = 1.0
        return v

    # -------------------------------------------------------------- gym-like
    def reset(self, seed: Optional[int] = None) -> int:
        """Reset to start and return the initial state index."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.agent = self.start
        self._steps = 0
        return self._to_idx(self.agent)

    def step(self, action: int) -> StepResult:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"Invalid action {action}")

        # Slippery transition: replace the action with a random one
        if self.slip_prob > 0.0 and self._rng.random() < self.slip_prob:
            action = int(self._rng.integers(self.n_actions))

        dr, dc = ACTION_DELTAS[action]
        proposed = (self.agent[0] + dr, self.agent[1] + dc)

        # Wall / boundary collision: stay in place
        if (not self._in_bounds(proposed)) or (proposed in self.walls):
            new_pos = self.agent
            bumped = True
        else:
            new_pos = proposed
            bumped = False

        self.agent = new_pos
        self._steps += 1

        # Compute reward and termination
        terminated = False
        truncated = False
        reward = self.step_penalty
        if new_pos == self.goal:
            reward = 1.0
            terminated = True
        elif new_pos in self.traps:
            reward = -1.0
            terminated = self.trap_terminal

        if self._steps >= self.max_steps and not terminated:
            truncated = True

        info = {"bumped": bumped, "pos": new_pos, "steps": self._steps}
        return StepResult(self._to_idx(new_pos), reward, terminated, truncated, info)

    # --------------------------------------------------------------- pretty
    def render(self) -> str:
        """Return a string rendering of the maze with the agent as ``A``."""
        out = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                if (r, c) == self.agent:
                    row.append("A")
                else:
                    row.append(self.grid[r, c])
            out.append("".join(row))
        return "\n".join(out)

    def shortest_path_length(self) -> int:
        """BFS from start to goal ignoring traps. Used for optimality ratios."""
        from collections import deque

        q = deque([(self.start, 0)])
        seen = {self.start}
        while q:
            (r, c), d = q.popleft()
            if (r, c) == self.goal:
                return d
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.height
                    and 0 <= nc < self.width
                    and (nr, nc) not in self.walls
                    and (nr, nc) not in seen
                ):
                    seen.add((nr, nc))
                    q.append(((nr, nc), d + 1))
        return -1  # unreachable
