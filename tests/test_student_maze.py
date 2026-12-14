import numpy as np
import pytest

from common.constants import N_ARMS, PATH_BINS, SIZES, START, arm_to_size_path, size_path_to_arm
from student.maze import bfs_distances, generate_maze, goal_bins, make_maze, render_ascii


def _same(m1, m2):
    return m1[0].shape == m2[0].shape and np.array_equal(m1[0], m2[0]) and m1[1:] == m2[1:]


# 1. determinism

@pytest.mark.parametrize("arm", range(N_ARMS))
def test_make_maze_is_deterministic_and_seed_dependent(arm):
    assert _same(make_maze(arm, 5), make_maze(arm, 5))
    grid, start, goal = make_maze(arm, 5)
    assert grid.dtype == np.uint8 and start == START
    distinct = {(make_maze(arm, s)[0].tobytes(), make_maze(arm, s)[2]) for s in range(20)}
    assert len(distinct) >= 10


def test_different_arms_with_same_seed_differ():
    for seed in range(10):
        mazes = [make_maze(arm, seed) for arm in range(N_ARMS)]
        for a in range(N_ARMS):
            for b in range(a + 1, N_ARMS):
                assert not _same(mazes[a], mazes[b])


def test_generate_maze_uses_only_the_given_rng():
    np.random.seed(0)
    a = generate_maze(11, np.random.default_rng(3))
    np.random.seed(1)
    b = generate_maze(11, np.random.default_rng(3))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        generate_maze(8, np.random.default_rng(0))


# 2. perfect maze

@pytest.mark.parametrize("size", SIZES)
def test_maze_is_perfect(size):
    for seed in range(50):
        grid = generate_maze(size, np.random.default_rng(seed))
        assert grid.shape == (size, size)
        assert grid[0].all() and grid[-1].all() and grid[:, 0].all() and grid[:, -1].all()
        assert not grid[1::2, 1::2].any()  # every cell is open
        assert grid[::2, ::2].all()  # squares at even-even coordinates are always wall
        open_ = grid == 0
        dist = bfs_distances(grid)
        assert np.array_equal(dist >= 0, open_)  # all open squares reachable
        edges = (open_[1:, :] & open_[:-1, :]).sum() + (open_[:, 1:] & open_[:, :-1]).sum()
        assert edges == open_.sum() - 1  # connected + edges = nodes - 1 => tree


def test_bfs_distances():
    grid = np.array([[1, 1, 1, 1, 1],
                     [1, 0, 0, 0, 1],
                     [1, 1, 1, 0, 1],
                     [1, 0, 0, 0, 1],
                     [1, 1, 1, 1, 1]], dtype=np.uint8)
    dist = bfs_distances(grid)
    assert dist[1, 1] == 0 and dist[1, 3] == 2 and dist[3, 1] == 6
    assert dist[0, 0] == -1 and dist[2, 1] == -1


# 3. goal bins

@pytest.mark.parametrize("size_idx", range(len(SIZES)))
def test_goal_is_in_the_right_rank_group(size_idx):
    n_candidates = (SIZES[size_idx] // 2) ** 2 - 1
    for seed in range(200):
        for path_idx in range(len(PATH_BINS)):
            arm = size_path_to_arm(size_idx, path_idx)
            grid, start, goal = make_maze(arm, seed)
            assert goal != start and goal[0] % 2 == 1 and goal[1] % 2 == 1

            bins = goal_bins(grid)
            assert sum(len(b) for b in bins) == n_candidates
            assert all(bins)  # never empty
            d = [[x[0] for x in b] for b in bins]
            assert max(d[0]) <= min(d[1]) and max(d[1]) <= min(d[2])
            assert goal in [(r, c) for _, r, c in bins[path_idx]]

            # Independent check: the goal's distance rank overlaps its group's index range.
            dist = bfs_distances(grid)
            cand = np.sort([dist[r, c] for r in range(1, grid.shape[0], 2)
                            for c in range(1, grid.shape[0], 2) if (r, c) != start])
            lo = np.searchsorted(cand, dist[goal], "left")
            hi = np.searchsorted(cand, dist[goal], "right") - 1
            group = np.array_split(np.arange(len(cand)), 3)[path_idx]
            assert lo <= group[-1] and hi >= group[0]


def test_smallest_maze_bins_are_never_empty():
    grid, _, _ = make_maze(0, 0)
    assert [len(b) for b in goal_bins(grid)] == [3, 3, 2]  # 8 candidates on 7x7


def test_render_ascii():
    grid, start, goal = make_maze(0, 0)
    text = render_ascii(grid, agent=start, goal=goal)
    rows = text.split("\n")
    assert len(rows) == 7 and all(len(r) == 7 for r in rows)
    assert text.count("A") == 1 and text.count("G") == 1
    assert set(text) <= set("#.AG\n")
    assert rows[1][1] == "A"
    assert arm_to_size_path(0) == (0, 0)
