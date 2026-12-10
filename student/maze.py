"""Maze generation (spec §1-4). Person A.

Grid convention: uint8 array of shape (N, N), 1 = wall, 0 = open. Cells sit at odd
coordinates, the squares between two cells are corridors, and the border is always wall.
"""

from collections import deque

import numpy as np

from common.constants import PATH_BINS, SIZES, START, arm_to_size_path

_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def generate_maze(size: int, rng: np.random.Generator) -> np.ndarray:
    """Perfect maze by iterative randomised DFS (recursive backtracker) from START."""
    if size < 3 or size % 2 == 0:
        raise ValueError(f"size must be odd and >= 3, got {size}")
    grid = np.ones((size, size), dtype=np.uint8)
    grid[START] = 0
    stack = [START]
    while stack:
        r, c = stack[-1]
        unvisited = [
            (dr, dc)
            for dr, dc in _STEPS
            if 0 < r + 2 * dr < size - 1 and 0 < c + 2 * dc < size - 1 and grid[r + 2 * dr, c + 2 * dc]
        ]
        if not unvisited:
            stack.pop()
            continue
        dr, dc = unvisited[rng.integers(len(unvisited))]
        grid[r + dr, c + dc] = 0  # knock down the wall between the two cells
        grid[r + 2 * dr, c + 2 * dc] = 0
        stack.append((r + 2 * dr, c + 2 * dc))
    return grid


def bfs_distances(grid: np.ndarray, start: tuple[int, int] = START) -> np.ndarray:
    """Steps from `start` to every square; -1 for walls and unreachable squares."""
    if grid[start]:
        raise ValueError(f"start {start} is a wall")
    rows, cols = grid.shape
    dist = np.full(grid.shape, -1, dtype=np.int64)
    dist[start] = 0
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _STEPS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not grid[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                queue.append((nr, nc))
    return dist


def goal_bins(grid: np.ndarray, dist: np.ndarray | None = None) -> list[list[tuple[int, int, int]]]:
    """§3: candidate goals split into short / medium / long by rank.

    Candidates are the cells at odd coordinates, minus the start, sorted by
    (distance, row, col) so ties break deterministically, then split into three
    groups with np.array_split. Returns three lists of (distance, row, col); none is empty.
    """
    if dist is None:
        dist = bfs_distances(grid)
    n = grid.shape[0]
    candidates = sorted(
        (int(dist[r, c]), r, c)
        for r in range(1, n, 2)
        for c in range(1, n, 2)
        if (r, c) != START
    )
    return [[candidates[i] for i in idx] for idx in np.array_split(np.arange(len(candidates)), len(PATH_BINS))]


def make_maze(arm: int, seed: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Deterministic maze for (arm, seed): returns (grid, start, goal).

    §4: arm -> (size_idx, path_idx). The maze is generated and the goal picked from bin
    `path_idx` with one rng seeded from [seed, arm], so the output depends only on (arm, seed).
    §11: seeds >= EVAL_SEED_OFFSET are reserved for evaluation.
    """
    size_idx, path_idx = arm_to_size_path(arm)
    rng = np.random.default_rng([seed, arm])
    grid = generate_maze(SIZES[size_idx], rng)
    group = goal_bins(grid)[path_idx]
    _, r, c = group[rng.integers(len(group))]
    return grid, START, (r, c)


def render_ascii(grid: np.ndarray, agent=None, goal=None) -> str:
    """'#' wall, '.' open, 'G' goal, 'A' agent (drawn over the goal if they coincide)."""
    chars = np.where(grid.astype(bool), "#", ".")
    if goal is not None:
        chars[tuple(goal)] = "G"
    if agent is not None:
        chars[tuple(agent)] = "A"
    return "\n".join("".join(row) for row in chars)
