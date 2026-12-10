import time

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from common.constants import (
    AGENT_CH, DOWN, EVAL_SEED_OFFSET, GOAL_CH, LEFT, N_ARMS, OBS_SHAPE, RIGHT, SIZES, START, UP,
    WALL_CH, arm_to_size_path, t_max,
)
from student.env import MazeEnv
from student.maze import bfs_distances, make_maze

MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}


def _agent(obs):
    (r,), (c,) = np.nonzero(obs[AGENT_CH])
    return int(r), int(c)


def _optimal_action(grid, pos, to_goal):
    for a, (dr, dc) in MOVES.items():
        r, c = pos[0] + dr, pos[1] + dc
        if not grid[r, c] and to_goal[r, c] == to_goal[pos] - 1:
            return a
    raise AssertionError("no move towards the goal")


# 4. observation

@pytest.mark.parametrize("arm", [0, 3, 6])
def test_observation(arm):
    env = MazeEnv(arm=arm)
    obs, info = env.reset(seed=0)
    n = SIZES[arm_to_size_path(arm)[0]]
    assert obs.shape == OBS_SHAPE and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs[AGENT_CH].sum() == 1 and obs[GOAL_CH].sum() == 1
    assert _agent(obs) == START
    assert (obs[WALL_CH, n:, :] == 1).all() and (obs[WALL_CH, :, n:] == 1).all()
    grid, _, goal = make_maze(arm, info["maze_seed"])
    assert np.array_equal(obs[WALL_CH, :n, :n], grid)
    assert obs[GOAL_CH][goal] == 1
    assert set(info) == {"arm", "maze_seed", "size", "optimal_len"} and info["size"] == n


# 5. dynamics

def test_bumping_a_wall_is_a_no_op():
    env = MazeEnv(arm=0)
    obs0, _ = env.reset(seed=0)
    obs, reward, terminated, truncated, _ = env.step(UP)  # (0, 1) is border wall
    assert _agent(obs) == START and reward == 0.0 and not terminated and not truncated
    assert np.array_equal(obs, obs0)


def test_moves_follow_actions():
    env = MazeEnv(arm=8)
    obs, info = env.reset(seed=1)
    grid, _, _ = make_maze(8, info["maze_seed"])
    rng = np.random.default_rng(0)
    pos = START
    for _ in range(200):
        a = int(rng.integers(4))
        obs, _, terminated, truncated, _ = env.step(a)
        r, c = pos[0] + MOVES[a][0], pos[1] + MOVES[a][1]
        if not grid[r, c]:
            pos = (r, c)
        assert _agent(obs) == pos
        if terminated or truncated:
            break


# 6. reward with a BFS-optimal agent

@pytest.mark.parametrize("arm", range(N_ARMS))
def test_optimal_agent_return(arm):
    env = MazeEnv(arm=arm)
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        grid, _, goal = make_maze(arm, info["maze_seed"])
        to_goal = bfs_distances(grid, goal)
        pos, ret, steps, done = START, 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, step_info = env.step(_optimal_action(grid, pos, to_goal))
            pos, ret, steps, done = _agent(obs), ret + reward, steps + 1, terminated or truncated
        assert terminated and not truncated and step_info["success"] is True
        assert steps == info["optimal_len"]
        assert ret == 1 - 0.9 * info["optimal_len"] / t_max(info["size"])


# 7. timeout

@pytest.mark.parametrize("arm", [0, 8])
def test_timeout(arm):
    env = MazeEnv(arm=arm)
    _, info = env.reset(seed=0)
    T = t_max(info["size"])
    ret = 0.0
    for t in range(1, T + 1):
        _, reward, terminated, truncated, step_info = env.step(UP)
        ret += reward
        assert not terminated
        assert truncated == (t == T)
    assert ret == 0.0 and step_info["success"] is False
    with pytest.raises(RuntimeError):
        env.step(UP)


# 8. set_arm

def test_set_arm_applies_at_next_reset():
    env = MazeEnv(arm=0)
    env.reset(seed=0)
    env.set_arm(8)
    _, _, _, _, info = env.step(DOWN)
    assert info["arm"] == 0 and info["size"] == 7
    obs, info = env.reset()
    assert info["arm"] == 8 and info["size"] == 15
    _, _, _, _, info = env.step(DOWN)
    assert info["arm"] == 8


# 9. maze_seed option and training seeds

@pytest.mark.parametrize("arm", [2, 7])
def test_maze_seed_option_reproduces_make_maze(arm):
    env = MazeEnv(arm=arm)
    seed = EVAL_SEED_OFFSET + 3
    obs, info = env.reset(options={"maze_seed": seed})
    grid, _, goal = make_maze(arm, seed)
    n = grid.shape[0]
    assert info["maze_seed"] == seed
    assert np.array_equal(obs[WALL_CH, :n, :n], grid) and obs[GOAL_CH][goal] == 1
    assert info["optimal_len"] == bfs_distances(grid)[goal]


def test_training_seeds_stay_below_eval_seeds():
    env = MazeEnv(arm=0)
    env.reset(seed=0)
    seeds = [env.reset()[1]["maze_seed"] for _ in range(1000)]
    assert max(seeds) < EVAL_SEED_OFFSET and len(set(seeds)) > 990
    with pytest.raises(ValueError):
        MazeEnv(train_seed_range=(0, EVAL_SEED_OFFSET + 1))


def test_reset_seed_is_reproducible():
    a, b = MazeEnv(arm=4), MazeEnv(arm=4)
    (obs_a, info_a), (obs_b, info_b) = a.reset(seed=7), b.reset(seed=7)
    assert np.array_equal(obs_a, obs_b) and info_a == info_b
    assert a.reset()[1] == b.reset()[1]  # later unseeded resets follow the same stream


# 10. gymnasium checker, render

def test_check_env():
    check_env(MazeEnv(), skip_render_check=False)


def test_render():
    env = MazeEnv(arm=0)
    env.reset(seed=0)
    text = env.render()
    assert text.count("A") == 1 and text.count("G") == 1 and len(text.split("\n")) == 7


# 11. vector env

def test_sync_vector_env():
    envs = gym.vector.SyncVectorEnv([lambda: MazeEnv() for _ in range(8)])
    obs, infos = envs.reset(seed=0)
    assert obs.shape == (8, *OBS_SHAPE)
    for _ in range(1000):
        obs, rewards, terminated, truncated, infos = envs.step(envs.action_space.sample())
        assert obs.shape == (8, *OBS_SHAPE) and ((rewards >= 0) & (rewards <= 1)).all()
    envs.call("set_arm", 4)
    assert envs.get_attr("arm") == (4,) * 8
    envs.close()


# speed: spec asks for well under 50 us per step

def test_step_speed():
    env = MazeEnv(arm=8)
    env.reset(seed=0)
    actions = np.random.default_rng(0).integers(4, size=20_000)
    steps, t0 = 0, time.perf_counter()
    for a in actions:
        _, _, terminated, truncated, _ = env.step(a)
        steps += 1
        if terminated or truncated:
            env.reset()
    assert (time.perf_counter() - t0) / steps < 50e-6
