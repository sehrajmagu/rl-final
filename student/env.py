"""Maze environment (spec §5-7). Person A."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from common.constants import (
    ACTION_DELTAS,
    AGENT_CH,
    EVAL_SEED_OFFSET,
    GOAL_CH,
    N_ACTIONS,
    OBS_SHAPE,
    WALL_CH,
    t_max,
)
from student.maze import bfs_distances, make_maze, render_ascii

_MOVES = tuple(ACTION_DELTAS[a] for a in range(N_ACTIONS))  # 0 up, 1 down, 2 left, 3 right


def goal_reward(t: int, n: int) -> float:
    """§6: reward for reaching the goal at step t in an N x N maze: 1 - 0.9 * t / T_max."""
    return 1.0 - 0.9 * t / t_max(n)


class MazeEnv(gym.Env):
    """One maze per episode, observed as a (3, 15, 15) grid (spec §5, §6).

    - Observation channels: wall, agent, goal. The N x N maze sits at [0:N, 0:N];
      everything outside it is wall.
    - Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall is a no-op.
    - Reward: 1 - 0.9 * t / T_max on reaching the goal at step t (counted from 1),
      which terminates; 0 otherwise. At t == T_max without the goal: truncated.
    - `set_arm` takes effect at the next reset; the running episode keeps its maze (§7).
    - `reset(options={"maze_seed": s})` plays make_maze(arm, s) (used by evaluation);
      otherwise the maze seed is drawn from `train_seed_range`, below the eval seeds.
    - info (every reset and step): arm (the episode's starting arm), maze_seed, size,
      optimal_len. On the final step also success (bool).
    - Optional reward shaping (off by default, used only in training): with shaping_coef > 0,
      each step's reward gets F = gamma * Phi(s') - Phi(s), Phi(s) = -shaping_coef * d(s), where
      d is the BFS distance to the goal and Phi = 0 at the goal (potential-based shaping, Ng,
      Harada & Russell 1999). info["shaping"] holds F, so reward - info["shaping"] is the
      unshaped reward. Success never depends on shaping.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        arm: int = 0,
        train_seed_range: tuple[int, int] = (0, EVAL_SEED_OFFSET),
        shaping_coef: float = 0.0,
        shaping_gamma: float = 0.99,
    ):
        super().__init__()
        if shaping_coef < 0:
            raise ValueError(f"shaping_coef must be >= 0, got {shaping_coef}")
        self.shaping_coef = float(shaping_coef)
        self.shaping_gamma = float(shaping_gamma)
        lo, hi = train_seed_range
        if not 0 <= lo < hi <= EVAL_SEED_OFFSET:
            raise ValueError(f"train_seed_range must lie in [0, {EVAL_SEED_OFFSET}), got {train_seed_range}")
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=OBS_SHAPE, dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.render_mode = "ansi"
        self.arm = arm
        self.train_seed_range = (lo, hi)
        self._grid = None
        self._done = True

    def set_arm(self, arm: int) -> None:
        """Use `arm` from the next reset onwards."""
        self.arm = arm

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "maze_seed" in options:
            maze_seed = int(options["maze_seed"])
        else:
            maze_seed = int(self.np_random.integers(*self.train_seed_range))

        arm = self.arm  # fixed for the whole episode
        grid, start, goal = make_maze(arm, maze_seed)
        n = grid.shape[0]
        self._grid, self._agent, self._goal = grid, start, goal
        self._t, self._t_max, self._n = 0, t_max(n), n
        self._done = False
        if self.shaping_coef > 0:
            self._dist_to_goal = bfs_distances(grid, goal)  # once per episode, from the goal
        self._info = {
            "arm": arm,
            "maze_seed": maze_seed,
            "size": n,
            "optimal_len": int(bfs_distances(grid, start)[goal]),
        }

        self._obs = np.zeros(OBS_SHAPE, dtype=np.float32)
        self._obs[WALL_CH] = 1.0
        self._obs[WALL_CH, :n, :n] = grid
        self._obs[AGENT_CH][start] = 1.0
        self._obs[GOAL_CH][goal] = 1.0
        return self._obs.copy(), dict(self._info)

    def step(self, action):
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        a = int(action)
        if not 0 <= a < N_ACTIONS:
            raise ValueError(f"invalid action {action}")

        self._t += 1
        r, c = self._agent
        dr, dc = _MOVES[a]
        nr, nc = r + dr, c + dc
        if not self._grid[nr, nc]:  # the border is wall, so (nr, nc) is always in bounds
            self._obs[AGENT_CH, r, c] = 0.0
            self._obs[AGENT_CH, nr, nc] = 1.0
            self._agent = (nr, nc)

        info = dict(self._info)
        terminated = self._agent == self._goal
        truncated = not terminated and self._t >= self._t_max
        reward = goal_reward(self._t, self._n) if terminated else 0.0
        if self.shaping_coef > 0:
            phi_next = 0.0 if terminated else self._phi(self._agent)
            shaping = self.shaping_gamma * phi_next - self._phi((r, c))
            reward += shaping
            info["shaping"] = shaping
        if terminated or truncated:
            self._done = True
            info["success"] = terminated
        return self._obs.copy(), reward, terminated, truncated, info

    def _phi(self, cell: tuple[int, int]) -> float:
        """Shaping potential: minus shaping_coef times the BFS distance from `cell` to the goal."""
        return -self.shaping_coef * float(self._dist_to_goal[cell])

    def render(self) -> str:
        if self._grid is None:
            raise RuntimeError("call reset() before render()")
        return render_ascii(self._grid, agent=self._agent, goal=self._goal)
