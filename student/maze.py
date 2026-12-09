"""Maze generation (spec §1-4). Person A."""

import numpy as np


def make_maze(arm: int, seed: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Build the maze for `arm` deterministically from `seed`.

    Spec:
    - §4: size_idx, path_idx = common.constants.arm_to_size_path(arm); N = SIZES[size_idx].
    - §1: randomised depth-first search (recursive backtracker) on an N x N grid, N odd.
      Cells sit at odd coordinates with walls between them, so the outer border is wall.
      The result is a perfect maze: exactly one path between any two cells.
      The agent starts at START = (1, 1).
    - §3: BFS from the start gives the distance to every open cell. Sort those distances
      into thirds: short = bottom third, medium = middle, long = top third. path_idx picks
      the third; the goal is chosen uniformly among its cells using the same seed.
    - §11: seeds >= EVAL_SEED_OFFSET are reserved for evaluation; training seeds stay below it.

    Left to Person A (record the choice in docs/shared-spec.md if it affects the other side):
    - whether thirds split by cell rank or by distance range, and how ties are split;
    - whether the start cell and corridor cells (between two cells) can be goals.

    Suggested return value: (walls, start, goal), with walls a bool array of shape (N, N)
    (True = wall) and start/goal as (row, col).
    """
    raise NotImplementedError("Person A: implement DFS maze + BFS path-length bins")
