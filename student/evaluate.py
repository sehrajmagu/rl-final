"""Held-out evaluation (spec §11). Person A."""

import numpy as np
import torch

from common.constants import EVAL_MAZES_PER_ARM, EVAL_SEED_OFFSET, N_ARMS
from student.env import MazeEnv

EVAL_SAMPLING_SEED = 12345


def eval_maze_seeds(n_mazes: int = EVAL_MAZES_PER_ARM) -> list[int]:
    """The held-out maze seeds, the same for every arm (make_maze mixes in the arm)."""
    return [EVAL_SEED_OFFSET + j for j in range(n_mazes)]


def evaluate(student, n_mazes: int = EVAL_MAZES_PER_ARM) -> np.ndarray:
    """Success rate on `n_mazes` fixed held-out mazes per arm. Returns float64, shape (9,).

    Spec §11:
    - Mazes make_maze(arm, EVAL_SEED_OFFSET + j), j = 0..n_mazes-1: the same in every run and call.
    - Actions are sampled from the policy, as in training (not greedy), with a separate
      torch.Generator seeded with EVAL_SAMPLING_SEED: evaluation never moves the training RNGs,
      and the same weights always give the same numbers.
    - Episodes end at the goal or at T_max = 4N^2, exactly as in training.
    - Fresh envs, never the training envs; evaluation steps don't count towards the budget.

    All 9 * n_mazes episodes run as one batch through `student.act(obs_batch, generator)`.
    """
    envs, obs = [], []
    for arm in range(N_ARMS):
        for maze_seed in eval_maze_seeds(n_mazes):
            env = MazeEnv(arm=arm)
            o, _ = env.reset(options={"maze_seed": maze_seed})
            envs.append(env)
            obs.append(o)
    obs = np.stack(obs)
    active = np.ones(len(envs), dtype=bool)
    success = np.zeros(len(envs), dtype=bool)
    generator = torch.Generator().manual_seed(EVAL_SAMPLING_SEED)

    while active.any():
        idx = np.flatnonzero(active)
        actions = student.act(obs[idx], generator)
        for i, action in zip(idx, actions):
            obs[i], _, terminated, truncated, info = envs[i].step(action)
            if terminated or truncated:
                active[i] = False
                success[i] = info["success"]

    return success.reshape(N_ARMS, n_mazes).mean(axis=1).astype(np.float64)
