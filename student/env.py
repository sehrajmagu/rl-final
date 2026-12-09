"""Maze environment (spec §5-7). Person A."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from common.constants import N_ACTIONS, OBS_SHAPE, t_max


def goal_reward(t: int, n: int) -> float:
    """§6: reward for reaching the goal at step t in an N x N maze: 1 - 0.9 * t / T_max."""
    return 1.0 - 0.9 * t / t_max(n)


class MazeEnv(gym.Env):
    """One maze episode at a time, on a grid padded to 15x15.

    Spec:
    - §5 observation: shape (3, 15, 15), binary channels wall, agent, goal
      (WALL_CH, AGENT_CH, GOAL_CH). The maze sits inside the 15x15 grid and the
      padding counts as wall.
    - §5 actions: 4 absolute moves, UP, DOWN, LEFT, RIGHT (see ACTION_DELTAS).
      Walking into a wall is a no-op.
    - §6 reward: goal_reward(t, N) on reaching the goal (terminated=True), 0 otherwise.
      truncated=True once t reaches T_max = 4N^2.
    - §7: `set_arm` changes the arm for the *next* reset; the current episode keeps its maze.

    Suggestion: put {'arm': start_arm, 'success': bool} in `info` when an episode ends,
    so the PPO loop can compute n_finished and batch_success (see common.interfaces.Student).
    """

    metadata = {"render_modes": []}

    def __init__(self, arm: int = 0, seed: int | None = None):
        super().__init__()
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=OBS_SHAPE, dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.arm = arm
        self.seed = seed

    def set_arm(self, arm: int) -> None:
        """Use `arm` from the next reset onwards."""
        self.arm = arm

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        raise NotImplementedError("Person A: sample a maze seed, call make_maze(self.arm, maze_seed)")

    def step(self, action: int):
        raise NotImplementedError("Person A: move, apply goal_reward, handle T_max truncation")
