"""FakeStudent's batch counting matches the real student's rule (spec §7, §15)."""

import math

import numpy as np

from common.constants import NUM_ENVS
from teacher.fake_student import FakeStudent


def _batches(arm: int, skill: float, n: int = 300, seed: int = 0):
    s = FakeStudent(seed=seed)
    s.skill[:] = skill
    return [s._sample_batch(arm) for _ in range(n)]


def test_every_env_counts_at_least_one_episode_and_never_nan():
    s = FakeStudent(seed=0)
    for u in range(500):
        out = s.train_one_update(u % 9)
        assert out["n_finished"] >= NUM_ENVS
        assert not math.isnan(out["batch_success"])
        assert 0.0 <= out["batch_success"] <= 1.0


def test_zero_skill_is_one_cut_failure_per_env():
    for arm in (0, 4, 8):
        assert all(b == (NUM_ENVS, 0.0) for b in _batches(arm, 0.0, n=50))


def test_perfect_small_maze_solver_finishes_several_episodes_per_env():
    # Only an env whose first success is slower than the whole rollout (~7% on 7x7) fails.
    batches = _batches(0, 1.0)
    assert np.mean([bs for _, bs in batches]) > 0.9
    assert np.mean([n for n, _ in batches]) > 2 * NUM_ENVS


def test_batch_success_is_speed_limited_on_big_mazes():
    # A perfect 15x15 solver still often needs longer than one 128-step rollout, so training
    # success sits well below evaluation success (spec §15), unlike on 7x7.
    big = np.mean([bs for _, bs in _batches(8, 1.0)])
    assert 0.2 < big < 0.7
    s = FakeStudent(seed=0)
    s.skill[:] = 1.0
    assert s.evaluate()[8] == 1.0
